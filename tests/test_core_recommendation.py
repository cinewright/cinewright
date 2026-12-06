"""Model recommendations (#44): the rule against recorded hardware profiles, one recommendation per host in the core,
the recommended text encoder variant as the store's default, and `GET /recommendations`.

The rule runs on the bundled registry (the real descriptors and their pinned file sizes); free disk is faked.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from conftest import API, BASE_URL, no_network
from fastapi.testclient import TestClient
from test_core_modelstore import Env, fixture_registry

from cinewright.api.schemas import Capability, HardwareProfile, HostRecommendation, InstallState, RecommendationList, SettingsPatch
from cinewright.app import create_app
from cinewright.config import Config
from cinewright.core.clock import to_iso
from cinewright.core.core import Core
from cinewright.core.modelstore import ModelStoreError, plan_files
from cinewright.core.recommendation import DISK_RESERVE_MB, recommend
from cinewright.core.registry import Registry

PROFILES = Path(__file__).parent / "data" / "hardware"
MIB = 1024 * 1024
GB = 1024**3
LTX = "ltx-2.3-distilled-22b"
Z_IMAGE = "z-image-turbo"
PLENTY = 2000 * GB  # free disk that holds every recommendation


def profile(name: str) -> HardwareProfile:
    return HardwareProfile.model_validate_json((PROFILES / f"{name}.json").read_text(encoding="utf-8"))


def without(*model_ids: str) -> Registry:
    """The bundled registry without `model_ids`."""
    bundled = Registry.load()
    return Registry([model for model in bundled.all() if model.id not in model_ids], bundled.components())


WAN_5B = "wan-2.2-ti2v-5b"
LONGCAT = "longcat-video"
FLF2V = "wan-2.1-flf2v-14b"
FUN_INP = "wan-2.1-fun-inp-14b"


def run(name: str, registry: Registry | None = None, *, country: str = "DE", free: int = PLENTY, **kwargs) -> HostRecommendation:
    return recommend(
        profile(name),
        registry or Registry.load(),
        host_name="Local",
        country=country,
        free_disk_bytes=free,
        free_disk_measured=True,
        **kwargs,
    )


def choices(rec: HostRecommendation) -> dict[str, tuple[str | None, str | None, bool]]:
    return {c.capability.value: (c.model_id, c.quant, c.offload) for c in rec.capabilities}


def reasons(rec: HostRecommendation) -> dict[str, str]:
    return {c.capability.value: c.reason for c in rec.capabilities}


def download(registry: Registry, installs: list[tuple[str, str]], variant: str) -> int:
    files = {f.key: f for model_id, quant in installs for f in plan_files(registry, model_id, quant, variant)}
    return sum(f.size_bytes for f in files.values())


def with_geo_exclusion(model_id: str, exclusions: list[str]) -> Registry:
    """The bundled registry with `model_id`'s licence excluding `exclusions`."""
    bundled = Registry.load()
    models = []
    for model in bundled.all():
        if model.id == model_id:
            model = model.model_copy(update={"license": model.license.model_copy(update={"geo_exclusions": exclusions})})
        models.append(model)
    return Registry(models, bundled.components())


# ---------------------------------------------------------------------- the rule on recorded profiles
#
# Tests of LTX-2.3's memory thresholds on small PCs run without the silent video models Wan 2.2 TI2V 5B, LongCat Video
# and the Wan 2.1 end-frame models (`without(WAN_5B, LONGCAT, FLF2V, FUN_INP)`): they are small enough to fill those PCs
# (test_8_gb_vram_with_32_gb_ram_gets_the_wan_5b_model_for_video; their single int8 files, 17 GB, fit offloaded where
# the two Wan 2.2 experts do not).


def test_16_gb_vram_with_64_gb_ram_gets_the_largest_quantizations_and_the_int8_text_encoder():
    rec = run("rtx-16gb-ram-64gb")

    # Z-Image bf16 (11.5 GB) fits into 16 GB of VRAM with the reserve; LTX-2.3 bf16 (35.4 GB) runs streamed from RAM.
    assert choices(rec) == {"t2i": (Z_IMAGE, "bf16", False), "t2v": (LTX, "bf16", True), "i2v": (LTX, "bf16", True)}
    assert reasons(rec)["t2i"].startswith("Z-Image Turbo 6B bf16, in VRAM: its weights (11.5 GB) fit into the 15.9 GB of VRAM")
    assert "with offloading" in reasons(rec)["t2v"] and "63.8 GB of RAM" in reasons(rec)["t2v"]
    # Gemma 3's bf16 text encoder (22.7 GB) is larger than the VRAM.
    assert rec.text_encoder_variant == "int8"
    assert rec.text_encoder_reason.startswith("The largest bf16 text encoder of the recommended models (22.7 GB) does not fit into")
    assert [(i.model_id, i.quant, i.capabilities) for i in rec.installs] == [
        (LTX, "bf16", [Capability.T2V, Capability.I2V]),
        (Z_IMAGE, "bf16", [Capability.T2I]),
    ]
    assert rec.download_bytes == download(Registry.load(), [(LTX, "bf16"), (Z_IMAGE, "bf16")], "int8")
    assert rec.shortfall_bytes == 0 and rec.free_disk_bytes == PLENTY and rec.free_disk_measured


def test_8_gb_vram_with_32_gb_ram_counts_the_offloaded_text_encoder_against_the_ram():
    rec = run("rtx-8gb-ram-32gb", without(WAN_5B, LONGCAT, FLF2V, FUN_INP))

    # Offloaded weights share the RAM with the text encoder. Even LTX-2.3 Q4_K_M (12.1 GB) with its int8 Gemma 3 text
    # encoder (12.3 GB) leaves less than the 8 GB reserve of the 31.8 GB, and so do both Wan 2.2 int8 quantizations, so
    # no video model is recommended; Z-Image bf16 (11.5 GB) with its int8 Qwen3 text encoder (4.1 GB) runs offloaded.
    assert choices(rec) == {"t2i": (Z_IMAGE, "bf16", True), "t2v": (None, None, False), "i2v": (None, None, False)}
    assert "8.0 GB of VRAM" in reasons(rec)["t2i"] and "31.8 GB of RAM" in reasons(rec)["t2i"]
    assert "with the text encoder (4.1 GB)" in reasons(rec)["t2i"]
    assert reasons(rec)["t2v"] == (
        "No model that offers t2v is expected to run here: even its smallest quantization needs more than the 8.0 GB of VRAM, "
        "or more than the 31.8 GB of RAM together with its text encoder, with room to spare."
    )
    assert rec.text_encoder_variant == "int8"
    assert "8.0 GB of VRAM" in rec.text_encoder_reason
    assert rec.download_bytes == download(without(WAN_5B, LONGCAT, FLF2V, FUN_INP), [(Z_IMAGE, "bf16")], "int8")


def test_offloading_needs_the_weights_and_the_text_encoder_in_ram_with_the_reserve():
    registry = without(WAN_5B, LONGCAT, FLF2V, FUN_INP)
    q4 = next(q for q in registry.get(LTX).quantizations if q.id == "Q4_K_M")
    weights = sum(f.size_bytes for f in q4.files) // MIB
    encoder = max(f.size_bytes for c in registry.requirements(LTX) for f in c.files if f.variant == "int8") // MIB
    ram = weights + encoder + 8 * 1024  # exactly LTX-2.3 Q4_K_M with the int8 text encoder and the 8 GB reserve
    host = profile("rtx-8gb-ram-32gb")

    def video(ram_mb: int) -> tuple[str | None, str | None, bool]:
        changed = host.model_copy(update={"ram_total_mb": ram_mb})
        rec = recommend(changed, registry, host_name="Local", country="DE", free_disk_bytes=PLENTY, free_disk_measured=True)
        return choices(rec)["t2v"]

    assert video(ram) == (LTX, "Q4_K_M", True)
    assert video(ram - 1) == (None, None, False)


def test_without_a_gpu_nothing_is_recommended_and_int8_applies():
    rec = run("no-gpu")

    assert choices(rec) == {"t2i": (None, None, False), "t2v": (None, None, False), "i2v": (None, None, False)}
    assert set(reasons(rec).values()) == {"No NVIDIA GPU was found, so no local model is expected to run on this host."}
    assert rec.installs == [] and rec.download_bytes == 0 and rec.shortfall_bytes == 0
    assert rec.text_encoder_variant == "int8"
    assert rec.text_encoder_reason == "No model is recommended, so the smaller int8 text encoder applies."


def test_bf16_text_encoder_only_when_vram_ram_and_free_disk_hold_it_with_headroom():
    rec = run("rtx-32gb-ram-128gb")
    assert rec.text_encoder_variant == "bf16"
    assert rec.text_encoder_reason.startswith("The bf16 text encoders fit into VRAM (22.7 GB of 31.8 GB)")
    assert rec.download_bytes == download(Registry.load(), [(LTX, "bf16"), (Z_IMAGE, "bf16")], "bf16")

    # The same host with a drive that holds the int8 download but not the bf16 one gets int8.
    int8 = download(Registry.load(), [(LTX, "bf16"), (Z_IMAGE, "bf16")], "int8")
    tight = run("rtx-32gb-ram-128gb", free=int8 + DISK_RESERVE_MB * MIB)
    assert tight.text_encoder_variant == "int8"
    assert "would not leave 10.0 GB free" in tight.text_encoder_reason
    assert choices(tight) == choices(rec) and tight.shortfall_bytes == 0


def test_a_chosen_text_encoder_variant_sizes_the_download():
    rec = run("rtx-16gb-ram-64gb", stored_variant="bf16")

    assert rec.text_encoder_variant == "int8"  # still the recommendation
    # The chosen bf16 Gemma 3 text encoder (22.7 GB) also sits in RAM next to offloaded weights: LTX-2.3 bf16 (35.4 GB)
    # no longer fits into the 63.8 GB with the reserve, Q8_0 does.
    assert choices(rec)["t2v"] == (LTX, "Q8_0", True)
    assert "with the text encoder (22.7 GB)" in reasons(rec)["t2v"]
    assert rec.download_bytes == download(Registry.load(), [(LTX, "Q8_0"), (Z_IMAGE, "bf16")], "bf16")


@pytest.mark.parametrize("name", ["rtx-16gb-ram-64gb", "rtx-8gb-ram-32gb", "no-gpu", "rtx-32gb-ram-128gb"])
def test_a_model_whose_licence_excludes_the_country_is_never_recommended(name):
    excluded = with_geo_exclusion(Z_IMAGE, ["EU"])

    rec = run(name, excluded, country="DE")

    assert Z_IMAGE not in {c.model_id for c in rec.capabilities} | {i.model_id for i in rec.installs}
    if name != "no-gpu":
        # t2i goes to the next model that offers it and fits: FLUX.2 Klein 4B, small enough for every one of these PCs.
        assert choices(rec)["t2i"][0] == "flux2-klein-4b"
        assert run(name, excluded, country="US").capabilities[0].model_id == Z_IMAGE  # the exclusion is per country


def test_with_every_model_of_a_capability_excluded_it_has_none_and_says_why():
    bundled = Registry.load()
    models = [m.model_copy(update={"license": m.license.model_copy(update={"geo_exclusions": ["EU"]})}) for m in bundled.all()]

    rec = run("rtx-16gb-ram-64gb", Registry(models, bundled.components()))

    assert rec.installs == []
    assert reasons(rec)["t2v"] == "The licence of every model that offers t2v excludes DE."


def test_too_little_free_disk_steps_down_quantizations_then_reports_the_shortfall():
    registry = Registry.load()
    smallest = download(registry, [(LTX, "Q4_K_M"), (Z_IMAGE, "int8")], "int8")
    reserve = DISK_RESERVE_MB * MIB

    # Room for LTX-2.3 Q8_0 with Z-Image bf16, not for bf16: the largest step down goes first (LTX bf16 -> Q8_0).
    middle = download(registry, [(LTX, "Q8_0"), (Z_IMAGE, "bf16")], "int8")
    rec = run("rtx-16gb-ram-64gb", free=middle + reserve)
    assert choices(rec)["t2v"] == (LTX, "Q8_0", True) and choices(rec)["t2i"] == (Z_IMAGE, "bf16", False)
    assert "The larger bf16 does not fit on the drive of the model store" in reasons(rec)["t2v"]
    assert rec.shortfall_bytes == 0

    # Not even the smallest quantizations fit: the shortfall is what is missing, the headroom included.
    rec = run("rtx-16gb-ram-64gb", free=40 * GB)
    assert choices(rec)["t2v"] == (LTX, "Q4_K_M", True) and choices(rec)["t2i"] == (Z_IMAGE, "int8", False)
    assert rec.download_bytes == smallest
    assert rec.shortfall_bytes == smallest + reserve - 40 * GB > 0


def test_an_installed_quantization_stays_chosen_when_the_rest_steps_down():
    registry = Registry.load()
    reserve = DISK_RESERVE_MB * MIB
    # LTX-2.3 bf16 is installed (its files, the int8 text encoder included, are in the store); Z-Image is not.
    present = {f.key for f in plan_files(registry, LTX, "bf16", "int8")}

    def missing(files):
        return sum(f.size_bytes for f in files if f.key not in present)

    z_int8 = missing(plan_files(registry, Z_IMAGE, "int8", "int8"))
    z_bf16 = missing(plan_files(registry, Z_IMAGE, "bf16", "int8"))
    free = z_int8 + reserve  # room for Z-Image int8 next to the installed LTX-2.3 bf16, not for Z-Image bf16
    assert z_bf16 + reserve > free

    states = {(LTX, "bf16"): InstallState.INSTALLED}
    rec = run("rtx-16gb-ram-64gb", free=free, stored_variant="int8", missing_bytes=missing, install_states=states)

    # Stepping LTX-2.3 down would download its smaller quantization on top, so only Z-Image steps down.
    assert choices(rec)["t2v"] == (LTX, "bf16", True) and choices(rec)["t2i"] == (Z_IMAGE, "int8", False)
    assert rec.download_bytes == z_int8 and rec.shortfall_bytes == 0
    assert [(i.model_id, i.installed) for i in rec.installs] == [(LTX, True), (Z_IMAGE, False)]


def test_the_text_encoder_variant_is_judged_against_the_quantizations_finally_picked():
    registry = Registry.load()
    reserve = DISK_RESERVE_MB * MIB
    # Room for LTX-2.3 Q8_0 and Z-Image bf16 with the bf16 text encoders, not for LTX-2.3 bf16 even with the int8 ones.
    stepped = [(LTX, "Q8_0"), (Z_IMAGE, "bf16")]
    free = download(registry, stepped, "bf16") + reserve
    assert download(registry, [(LTX, "bf16"), (Z_IMAGE, "bf16")], "int8") + reserve > free

    rec = run("rtx-32gb-ram-128gb", free=free)

    # The disk steps LTX-2.3 down first (with int8, so the text encoder costs no model a larger quantization); the
    # bf16 text encoders then fit next to the stepped-down choice.
    assert choices(rec)["t2v"] == (LTX, "Q8_0", False) and choices(rec)["t2i"] == (Z_IMAGE, "bf16", False)
    assert rec.text_encoder_variant == "bf16"
    assert rec.download_bytes == download(registry, stepped, "bf16") and rec.shortfall_bytes == 0


def test_a_quota_smaller_than_the_recommended_models_steps_them_down():
    registry = Registry.load()
    full = download(registry, [(LTX, "bf16"), (Z_IMAGE, "bf16")], "int8")
    stepped = download(registry, [(LTX, "Q8_0"), (Z_IMAGE, "bf16")], "int8")
    assert stepped < full

    # Plenty of free disk, but a quota that holds LTX-2.3 Q8_0 with Z-Image bf16, not LTX-2.3 bf16: installing both
    # would make the quota step remove the first. The largest step down goes first, as for the disk.
    rec = run("rtx-16gb-ram-64gb", quota_bytes=stepped)

    assert choices(rec)["t2v"] == (LTX, "Q8_0", True) and choices(rec)["t2i"] == (Z_IMAGE, "bf16", False)
    assert "The larger bf16 does not fit within the model store quota next to the other recommendations." in reasons(rec)["t2v"]
    assert rec.quota_bytes == stepped and rec.quota_shortfall_bytes == 0 and rec.shortfall_bytes == 0
    assert rec.download_bytes == stepped

    # Without a quota nothing steps down.
    assert run("rtx-16gb-ram-64gb").quota_bytes is None and choices(run("rtx-16gb-ram-64gb"))["t2v"] == (LTX, "bf16", True)


def test_a_quota_below_the_smallest_recommended_models_is_a_quota_shortfall():
    registry = Registry.load()
    smallest = download(registry, [(LTX, "Q4_K_M"), (Z_IMAGE, "int8")], "int8")

    rec = run("rtx-16gb-ram-64gb", quota_bytes=30 * GB)

    assert choices(rec)["t2v"] == (LTX, "Q4_K_M", True) and choices(rec)["t2i"] == (Z_IMAGE, "int8", False)
    assert rec.quota_shortfall_bytes == smallest - 30 * GB > 0
    assert rec.shortfall_bytes == 0  # the drive holds it; only the quota does not


def test_installing_part_of_the_recommendation_within_a_quota_does_not_change_it():
    registry = Registry.load()
    quota = download(registry, [(LTX, "Q8_0"), (Z_IMAGE, "bf16")], "int8")
    before = run("rtx-16gb-ram-64gb", quota_bytes=quota)

    # LTX-2.3 Q8_0 registered (its files, the text encoder included, are in the store); Z-Image still downloads.
    present = {f.key for f in plan_files(registry, LTX, "Q8_0", "int8")}

    def missing(files):
        return sum(f.size_bytes for f in files if f.key not in present)

    states = {(LTX, "Q8_0"): InstallState.INSTALLED}
    after = run("rtx-16gb-ram-64gb", quota_bytes=quota, stored_variant="int8", missing_bytes=missing, install_states=states)
    assert choices(after) == choices(before) and after.quota_shortfall_bytes == 0

    # Once everything is installed, a quota lowered since then changes nothing: nothing is left to download, and the
    # installed quantizations stay the recommended ones.
    states = {(LTX, "Q8_0"): InstallState.INSTALLED, (Z_IMAGE, "bf16"): InstallState.INSTALLED}
    done = run("rtx-16gb-ram-64gb", quota_bytes=10 * GB, stored_variant="int8", missing_bytes=lambda files: 0, install_states=states)
    assert choices(done) == choices(before) and done.quota_shortfall_bytes == 0 and done.download_bytes == 0


def test_bf16_text_encoder_only_when_the_quota_holds_it():
    registry = Registry.load()
    installs = [(LTX, "bf16"), (Z_IMAGE, "bf16")]
    int8 = download(registry, installs, "int8")
    assert download(registry, installs, "bf16") > int8

    rec = run("rtx-32gb-ram-128gb", quota_bytes=int8)

    assert choices(rec)["t2v"] == (LTX, "bf16", True)
    assert rec.text_encoder_variant == "int8"
    assert "exceed the model store quota" in rec.text_encoder_reason
    assert rec.quota_shortfall_bytes == 0


def test_files_already_in_the_store_need_no_space():
    registry = Registry.load()
    full = run("rtx-16gb-ram-64gb")

    # Once the recommended models are installed, free disk dropped, but nothing is left to download: the choice holds.
    states = {(LTX, "bf16"): InstallState.INSTALLED, (Z_IMAGE, "bf16"): InstallState.INSTALLED}
    rec = run("rtx-16gb-ram-64gb", free=5 * GB, missing_bytes=lambda files: 0, install_states=states)
    assert choices(rec) == choices(full)
    assert rec.download_bytes == 0 and rec.shortfall_bytes == 0
    assert all(install.installed for install in rec.installs)
    assert rec.installs[0].size_bytes == download(registry, [(LTX, "bf16")], "int8")


def test_an_installed_quantization_that_runs_satisfies_the_model_without_a_new_download():
    registry = Registry.load()
    # LTX-2.3 Q8_0 is installed (its files, the int8 text encoder included, are in the store); bf16 would also run.
    present = {f.key for f in plan_files(registry, LTX, "Q8_0", "int8")}

    def missing(files):
        return sum(f.size_bytes for f in files if f.key not in present)

    states = {(LTX, "Q8_0"): InstallState.INSTALLED}
    rec = run("rtx-16gb-ram-64gb", stored_variant="int8", missing_bytes=missing, install_states=states)

    # The installed Q8_0 serves t2v and i2v instead of another download of LTX-2.3 bf16; only Z-Image is left to install.
    assert choices(rec)["t2v"] == (LTX, "Q8_0", True) and choices(rec)["i2v"] == (LTX, "Q8_0", True)
    assert choices(rec)["t2i"] == (Z_IMAGE, "bf16", False)
    assert reasons(rec)["t2v"].startswith("LTX-2 2.3 Distilled 1.0 22B Q8_0 is installed and expected to run, with offloading")
    assert "The larger bf16 is expected to run too; install it in the Models view if you want it." in reasons(rec)["t2v"]
    assert [(i.model_id, i.quant, i.installed) for i in rec.installs] == [(LTX, "Q8_0", True), (Z_IMAGE, "bf16", False)]
    assert rec.download_bytes == missing(plan_files(registry, Z_IMAGE, "bf16", "int8"))

    # With Z-Image installed too, nothing is left to install, so calibration is next.
    states[(Z_IMAGE, "int8")] = InstallState.INSTALLED
    done = run("rtx-16gb-ram-64gb", stored_variant="int8", missing_bytes=lambda files: 0, install_states=states)
    assert choices(done)["t2i"] == (Z_IMAGE, "int8", False)
    assert all(install.installed for install in done.installs) and done.download_bytes == 0

    # An install in progress does not count: the largest quantization that runs stays recommended.
    downloading = run("rtx-16gb-ram-64gb", install_states={(LTX, "Q8_0"): InstallState.DOWNLOADING})
    assert choices(downloading)["t2v"] == (LTX, "bf16", True)


def test_an_installed_quantization_that_does_not_run_leaves_the_pick_by_size():
    # With the bf16 text encoder in RAM next to it, LTX-2.3 bf16 is not expected to run on 64 GB of RAM (see
    # test_a_chosen_text_encoder_variant_sizes_the_download), so its installed bf16 does not count: the pick by size
    # stays Q8_0, the largest that runs.
    rec = run("rtx-16gb-ram-64gb", stored_variant="bf16", install_states={(LTX, "bf16"): InstallState.INSTALLED})
    assert choices(rec)["t2v"] == (LTX, "Q8_0", True)
    assert "is installed" not in reasons(rec)["t2v"]
    assert [(i.model_id, i.quant, i.installed) for i in rec.installs][0] == (LTX, "Q8_0", False)

    # On 8 GB of VRAM with 32 GB of RAM no LTX-2.3 quantization is expected to run, installed or not.
    rec = run("rtx-8gb-ram-32gb", without(WAN_5B, LONGCAT, FLF2V, FUN_INP), install_states={(LTX, "Q4_K_M"): InstallState.INSTALLED})
    assert choices(rec)["t2v"] == (None, None, False) and LTX not in {i.model_id for i in rec.installs}


# ---------------------------------------------------------------------- why no video model is offered (video notice)


def test_8_gb_vram_with_32_gb_ram_gets_no_video_model_for_lack_of_about_half_a_gigabyte_of_ram():
    registry = without(WAN_5B, LONGCAT, FLF2V, FUN_INP)
    q4 = next(q for q in registry.get(LTX).quantizations if q.id == "Q4_K_M")
    weights = sum(f.size_bytes for f in q4.files) // MIB
    encoder = max(f.size_bytes for c in registry.requirements(LTX) for f in c.files if f.variant == "int8") // MIB
    host = profile("rtx-8gb-ram-32gb")
    # The closest video model is LTX-2.3 Q4_K_M offloaded: its weights, its int8 text encoder and the 8 GB reserve.
    short = (weights + encoder + 8 * 1024 - host.ram_total_mb) * MIB

    rec = run("rtx-8gb-ram-32gb", without(WAN_5B, LONGCAT, FLF2V, FUN_INP))

    by_capability = {c.capability.value: c for c in rec.capabilities}
    assert (by_capability["t2v"].limit, by_capability["t2v"].missing_bytes) == ("ram", short)
    assert (by_capability["i2v"].limit, by_capability["i2v"].missing_bytes) == ("ram", short)
    assert by_capability["t2i"].limit is None and by_capability["t2i"].missing_bytes is None
    assert rec.video_notice is not None
    assert (rec.video_notice.limit, rec.video_notice.missing_bytes, rec.video_notice.dismissed) == ("ram", short, False)
    assert round(short / GB, 1) == 0.5  # about half a gigabyte, as Setup words it
    # Images still get their model as before.
    assert choices(rec)["t2i"] == (Z_IMAGE, "bf16", True)


def test_an_upgrade_is_not_suggested_when_the_store_with_both_quantizations_exceeds_the_quota():
    registry = Registry.load()
    # Z-Image bf16 and LTX-2.3 Q4_K_M are installed; Q8_0 would run too. Installing Q8_0 keeps Q4_K_M, so a quota between
    # the set with Q8_0 in place of Q4_K_M and the store with both would make its quota step remove another model.
    installed = [(Z_IMAGE, "bf16"), (LTX, "Q4_K_M")]
    present = {f.key for model_id, quant in installed for f in plan_files(registry, model_id, quant, "int8")}

    def missing(files):
        return sum(f.size_bytes for f in files if f.key not in present)

    states = {key: InstallState.INSTALLED for key in installed}
    suggestion = "The larger Q8_0 is expected to run too"
    in_place = download(registry, [(Z_IMAGE, "bf16"), (LTX, "Q8_0")], "int8")
    both = download(registry, [*installed, (LTX, "Q8_0")], "int8")
    assert in_place < both

    def t2v_reason(quota: int) -> str:
        rec = run("rtx-16gb-ram-64gb", stored_variant="int8", missing_bytes=missing, install_states=states, quota_bytes=quota)
        assert choices(rec)["t2v"] == (LTX, "Q4_K_M", True)
        return reasons(rec)["t2v"]

    assert suggestion not in t2v_reason(in_place)
    assert suggestion not in t2v_reason(both - 1)
    assert suggestion in t2v_reason(both)


def smallest_ltx() -> tuple[int, int]:
    """LTX-2.3 Q4_K_M's weights and its int8 text encoder, in MB."""
    registry = without(WAN_5B, LONGCAT, FLF2V, FUN_INP)
    q4 = next(q for q in registry.get(LTX).quantizations if q.id == "Q4_K_M")
    encoder = max(f.size_bytes for c in registry.requirements(LTX) for f in c.files if f.variant == "int8") // MIB
    return sum(f.size_bytes for f in q4.files) // MIB, encoder


def with_memory(vram_mb: int, ram_mb: int) -> HostRecommendation:
    host = profile("rtx-8gb-ram-32gb")
    changed = host.model_copy(update={"ram_total_mb": ram_mb, "gpus": [host.gpus[0].model_copy(update={"vram_total_mb": vram_mb})]})
    small = without(WAN_5B, LONGCAT, FLF2V, FUN_INP)
    return recommend(changed, small, host_name="Local", country="DE", free_disk_bytes=PLENTY, free_disk_measured=True)


def test_too_little_vram_for_any_model_names_the_vram_that_alone_makes_one_run():
    weights, encoder = smallest_ltx()

    # With 64 GB of RAM the offloaded Q4_K_M fits, so 6 GB of VRAM is enough: 2 GB are missing.
    roomy = with_memory(4096, 64 * 1024)
    assert roomy.video_notice is not None
    assert (roomy.video_notice.limit, roomy.video_notice.missing_bytes) == ("vram", 2 * GB)
    assert choices(with_memory(6144, 64 * 1024))["t2v"][0] == LTX

    # With 16 GB of RAM, 6 GB of VRAM would still offer no video model: what is missing is the VRAM that holds Q4_K_M.
    assert weights + encoder + 8 * 1024 > 16 * 1024
    tight = with_memory(4096, 16 * 1024)
    short = (weights + 4 * 1024 - 4096) * MIB
    assert tight.video_notice is not None
    assert (tight.video_notice.limit, tight.video_notice.missing_bytes) == ("vram", short)
    assert short > 2 * GB
    # That much more VRAM is enough on its own.
    assert choices(with_memory(4096 + short // MIB, 16 * 1024))["t2v"][0] == LTX
    assert choices(with_memory(4096 + short // MIB - 1, 16 * 1024))["t2v"][0] is None


def test_no_video_notice_where_a_video_model_fits_or_nothing_would_help():
    assert run("rtx-16gb-ram-64gb").video_notice is None
    assert run("rtx-32gb-ram-128gb").video_notice is None
    # Without a GPU more RAM or disk would not help, and the hardware panel already says why.
    no_gpu = run("no-gpu")
    assert no_gpu.video_notice is None and {c.limit for c in no_gpu.capabilities} == {"no_gpu"}
    # Nor does it when every video model's licence excludes the country.
    bundled = Registry.load()
    models = [
        m.model_copy(update={"license": m.license.model_copy(update={"geo_exclusions": ["EU"]})})
        if Capability.T2V in m.capabilities or Capability.I2V in m.capabilities
        else m
        for m in bundled.all()
    ]
    excluded = run("rtx-8gb-ram-32gb", Registry(models, bundled.components()))
    assert excluded.video_notice is None and {c.limit for c in excluded.capabilities if c.model_id is None} == {"licence"}
    # Also below the VRAM minimum: more graphics memory would not help either.
    host = profile("rtx-8gb-ram-32gb")
    small = host.model_copy(update={"gpus": [host.gpus[0].model_copy(update={"vram_total_mb": 4096})]})
    low = recommend(
        small, Registry(models, bundled.components()), host_name="Local", country="DE", free_disk_bytes=PLENTY, free_disk_measured=True
    )
    assert low.video_notice is None
    assert {c.capability.value: c.limit for c in low.capabilities if c.model_id is None}["t2v"] == "licence"


def test_a_video_model_that_does_not_fit_the_free_disk_or_the_quota_names_that_shortfall():
    disk = run("rtx-16gb-ram-64gb", free=40 * GB)
    assert disk.video_notice is not None
    assert (disk.video_notice.limit, disk.video_notice.missing_bytes) == ("disk", disk.shortfall_bytes)

    quota = run("rtx-16gb-ram-64gb", quota_bytes=30 * GB)
    assert quota.video_notice is not None
    assert (quota.video_notice.limit, quota.video_notice.missing_bytes) == ("quota", quota.quota_shortfall_bytes)

    # An installed video model needs nothing more: a shortfall then concerns only the image model.
    present = {f.key for f in plan_files(Registry.load(), LTX, "Q4_K_M", "int8")}

    def missing(files):
        return sum(f.size_bytes for f in files if f.key not in present)

    states = {(LTX, "Q4_K_M"): InstallState.INSTALLED}
    installed = run("rtx-16gb-ram-64gb", free=1 * GB, stored_variant="int8", missing_bytes=missing, install_states=states)
    assert installed.shortfall_bytes > 0 and installed.video_notice is None


def test_a_larger_quantization_is_suggested_only_when_it_fits_the_free_disk_and_the_quota():
    registry = Registry.load()
    reserve = DISK_RESERVE_MB * MIB
    # LTX-2.3 Q8_0 and Z-Image bf16 are installed; LTX-2.3 bf16 would run too.
    present = {f.key for model_id, quant in [(LTX, "Q8_0"), (Z_IMAGE, "bf16")] for f in plan_files(registry, model_id, quant, "int8")}

    def missing(files):
        return sum(f.size_bytes for f in files if f.key not in present)

    states = {(LTX, "Q8_0"): InstallState.INSTALLED, (Z_IMAGE, "bf16"): InstallState.INSTALLED}
    bf16 = missing(plan_files(registry, LTX, "bf16", "int8"))
    suggestion = "The larger bf16 is expected to run too; install it in the Models view if you want it."

    def t2v_reason(**kwargs) -> str:
        rec = run("rtx-16gb-ram-64gb", stored_variant="int8", missing_bytes=missing, install_states=states, **kwargs)
        assert choices(rec)["t2v"] == (LTX, "Q8_0", True)
        return reasons(rec)["t2v"]

    assert suggestion in t2v_reason(free=bf16 + reserve)
    # A drive that does not hold LTX-2.3 bf16 with the reserve: the Models view would refuse it, so it is not suggested.
    assert suggestion not in t2v_reason(free=bf16 + reserve - 1)
    # Nor when the store with LTX-2.3 bf16 exceeds the quota; installing bf16 keeps the installed Q8_0, so it counts.
    with_bf16 = download(registry, [(LTX, "Q8_0"), (LTX, "bf16"), (Z_IMAGE, "bf16")], "int8")
    assert suggestion in t2v_reason(quota_bytes=with_bf16)
    assert suggestion not in t2v_reason(quota_bytes=with_bf16 - 1)


# ---------------------------------------------------------------------- the core: one recommendation per host

FREE_LOCAL = 900 * GB


@pytest.fixture
def local_core(config: Config):
    instance = Core(
        config,
        registry=Registry.load(),
        detect=lambda data_dir, host_id="local": profile("rtx-16gb-ram-64gb").model_copy(update={"host_id": host_id}),
        download_transport=httpx.MockTransport(no_network),
        free_disk=lambda path: FREE_LOCAL,
    )
    instance.detect_hardware()
    yield instance
    instance.close()


def add_host(core: Core, host_id: str, name: str, recorded: HardwareProfile | None, *, revoked: bool = False) -> None:
    now = to_iso(core.clock())
    core.db.execute(
        "INSERT INTO hosts (id, name, kind, allowed_data_classes, enrolled_at, revoked_at, created_at) "
        "VALUES (?, ?, 'remote_own', ?, ?, ?, ?)",
        (host_id, name, json.dumps(["public", "private"]), now, now if revoked else None, now),
    )
    if recorded is not None:
        core.db.execute(
            "INSERT INTO hardware_profiles (host_id, profile, detected_at) VALUES (?, ?, ?)",
            (host_id, recorded.model_dump_json(), to_iso(recorded.detected_at)),
        )


def test_two_hosts_get_one_recommendation_each_local_free_disk_read_now_remote_from_its_profile(local_core):
    second = profile("rtx-32gb-ram-128gb")
    add_host(local_core, "workstation", "Workstation", second)
    add_host(local_core, "no-profile", "Not reported", None)  # no stored profile: no recommendation
    add_host(local_core, "revoked", "Revoked", profile("rtx-8gb-ram-32gb"), revoked=True)

    items = local_core.recommendations().items

    assert [(item.host_id, item.host_name) for item in items] == [("local", "Local"), ("workstation", "Workstation")]
    local, remote = items
    assert local.free_disk_bytes == FREE_LOCAL and local.free_disk_measured  # the faked reading, not the profile's snapshot
    assert remote.free_disk_bytes == second.disk_free_mb * MIB and not remote.free_disk_measured
    assert choices(local)["t2v"] == (LTX, "bf16", True) and local.text_encoder_variant == "int8"
    assert choices(remote)["t2v"] == (LTX, "bf16", True) and remote.text_encoder_variant == "bf16"
    assert not any(install.installed for item in items for install in item.installs)


def test_the_quota_applies_to_the_local_host_only(local_core):
    add_host(local_core, "workstation", "Workstation", profile("rtx-16gb-ram-64gb"))
    local_core.update_settings(SettingsPatch(model_store_quota_gb=30))

    local, remote = local_core.recommendations().items

    assert local.quota_bytes == 30 * GB and local.quota_shortfall_bytes > 0
    assert choices(local)["t2v"] == (LTX, "Q4_K_M", True)
    # The core does not manage the store of another host, so its quota does not apply there.
    assert remote.quota_bytes is None and remote.quota_shortfall_bytes == 0 and choices(remote)["t2v"] == (LTX, "bf16", True)


def test_the_local_recommendation_reports_the_install_state_of_each_recommended_quantization(local_core):
    local_core.db.execute("INSERT INTO installed_models (model_id, quant, state) VALUES (?, 'bf16', 'downloading')", (LTX,))
    local_core.db.execute("INSERT INTO installed_models (model_id, quant, state) VALUES (?, 'bf16', 'installed')", (Z_IMAGE,))

    local = local_core.recommendations().items[0]

    states = {(i.model_id, i.quant): (i.install_state, i.installed) for i in local.installs}
    assert states == {(LTX, "bf16"): (InstallState.DOWNLOADING, False), (Z_IMAGE, "bf16"): (InstallState.INSTALLED, True)}


def test_get_recommendations_serves_them(local_core):
    client = TestClient(create_app(local_core), base_url=BASE_URL)

    response = client.get(f"{API}/recommendations")

    assert response.status_code == 200, response.text
    body = RecommendationList.model_validate(response.json())
    assert [item.host_id for item in body.items] == ["local"]
    assert body.items[0] == local_core.recommendations().items[0]


def test_get_recommendations_follows_the_configured_country(config: Config):
    core = Core(
        config,
        registry=with_geo_exclusion(Z_IMAGE, ["EU"]),
        detect=lambda data_dir, host_id="local": profile("rtx-16gb-ram-64gb").model_copy(update={"host_id": host_id}),
        download_transport=httpx.MockTransport(no_network),
        free_disk=lambda path: FREE_LOCAL,
    )
    try:
        core.detect_hardware()
        client = TestClient(create_app(core), base_url=BASE_URL)

        def recommended() -> set[str | None]:
            response = client.get(f"{API}/recommendations")
            assert response.status_code == 200, response.text
            local = RecommendationList.model_validate(response.json()).items[0]
            return {c.model_id for c in local.capabilities} | {i.model_id for i in local.installs}

        core.update_settings(SettingsPatch(country="DE"))
        assert Z_IMAGE not in recommended()
        core.update_settings(SettingsPatch(country="US"))
        assert Z_IMAGE in recommended()
    finally:
        core.close()


def test_a_stored_variant_is_the_applied_one_and_sizes_the_download(local_core):
    # A host that kept int8 from an earlier default, with a profile whose recommendation is bf16.
    local_core.db.execute(
        "UPDATE hardware_profiles SET profile = ? WHERE host_id = 'local'",
        (profile("rtx-32gb-ram-128gb").model_copy(update={"host_id": "local"}).model_dump_json(),),
    )
    local_core.db.execute("UPDATE hosts SET text_encoder_variant = 'int8' WHERE id = 'local'")

    local = local_core.recommendations().items[0]

    registry = Registry.load()
    assert local.text_encoder_variant == "bf16" and local.text_encoder_reason.startswith("The bf16 text encoders fit")
    assert local.applied_text_encoder_variant == "int8"
    picked = [(i.model_id, i.quant) for i in local.installs]
    assert local.download_bytes == download(registry, picked, "int8")
    # With nothing chosen and nothing installing, the recommended variant applies.
    local_core.db.execute("UPDATE hosts SET text_encoder_variant = NULL WHERE id = 'local'")
    local = local_core.recommendations().items[0]
    assert local.applied_text_encoder_variant == local.text_encoder_variant == "bf16"


def test_the_other_variant_can_be_chosen_while_none_is_stored_and_bf16_is_recommended(local_core):
    local_core.db.execute(
        "UPDATE hardware_profiles SET profile = ? WHERE host_id = 'local'",
        (profile("rtx-32gb-ram-128gb").model_copy(update={"host_id": "local"}).model_dump_json(),),
    )
    assert local_core.models.stored_variant() is None and local_core.models.text_encoder_variant() == "bf16"

    local_core.models.run_switch(local_core.models.prepare_switch("int8"))

    assert local_core.models.stored_variant() == "int8" and local_core.models.text_encoder_variant() == "int8"
    assert local_core.recommendations().items[0].applied_text_encoder_variant == "int8"


def test_the_local_recommendation_keeps_an_installed_quantization_that_runs(local_core):
    local_core.db.execute("INSERT INTO installed_models (model_id, quant, state) VALUES (?, 'Q8_0', 'installed')", (LTX,))

    local = local_core.recommendations().items[0]

    assert choices(local)["t2v"] == (LTX, "Q8_0", True)
    assert [(i.model_id, i.quant, i.installed) for i in local.installs][0] == (LTX, "Q8_0", True)


def test_the_recommended_variant_is_the_default_while_the_host_has_none(local_core):
    assert local_core.models.stored_variant() is None
    assert local_core.models.text_encoder_variant() == "int8"  # the recommendation for 16 GB of VRAM

    local_core.db.execute(
        "UPDATE hardware_profiles SET profile = ? WHERE host_id = 'local'",
        (profile("rtx-32gb-ram-128gb").model_copy(update={"host_id": "local"}).model_dump_json(),),
    )
    assert local_core.models.text_encoder_variant() == "bf16"

    local_core.db.execute("UPDATE hosts SET text_encoder_variant = 'int8' WHERE id = 'local'")
    assert local_core.models.text_encoder_variant() == "int8"  # a chosen variant wins


def test_an_install_in_progress_sizes_the_local_download_with_its_variant(local_core):
    def set_profile(name: str) -> None:
        local_core.db.execute(
            "UPDATE hardware_profiles SET profile = ? WHERE host_id = 'local'",
            (profile(name).model_copy(update={"host_id": "local"}).model_dump_json(),),
        )

    set_profile("rtx-32gb-ram-128gb")
    install = local_core.models.prepare_install(Z_IMAGE, "bf16")
    assert install.variant == "bf16"
    set_profile("rtx-16gb-ram-64gb")  # the recommended variant flips to int8 while the first install downloads

    local = local_core.recommendations().items[0]

    registry = Registry.load()
    assert local.text_encoder_variant == "int8"  # the recommendation, as displayed
    assert local.applied_text_encoder_variant == "bf16"  # what the install in progress registers, and the download's variant
    # What the store installs: with the bf16 text encoder in RAM, LTX-2.3 bf16 no longer fits the 64 GB, Q8_0 does.
    assert choices(local)["t2v"] == (LTX, "Q8_0", True)
    assert local.download_bytes == download(registry, [(LTX, "Q8_0"), (Z_IMAGE, "bf16")], "bf16")
    assert local.installs[1].size_bytes == download(registry, [(Z_IMAGE, "bf16")], "bf16")
    with pytest.raises(ModelStoreError):
        local_core.models.run_install(install, cancelled=lambda: True)


def test_installs_in_progress_keep_the_variant_they_started_with(tmp_path):
    env = Env(tmp_path)
    try:
        default = ["bf16"]
        env.store = env.new_store(default_variant=lambda: default[0])
        assert env.store.text_encoder_variant() == "bf16"

        install = env.store.prepare_install(Z_IMAGE, "int8")
        default[0] = "int8"  # free disk dropped meanwhile, so the recommendation changed

        assert install.variant == "bf16" and env.store.text_encoder_variant() == "bf16"
        assert env.store.prepare_install(LTX, "Q4_K_M").variant == "bf16"
    finally:
        env.db.close()


def test_missing_bytes_counts_only_what_the_store_does_not_hold(tmp_path):
    env = Env(tmp_path)
    try:
        registry, _ = fixture_registry()
        files = plan_files(registry, Z_IMAGE, "int8", "int8")
        assert env.store.missing_bytes(files) == sum(f.size_bytes for f in files)

        env.store.install(Z_IMAGE, "int8")

        assert env.store.missing_bytes(files) == 0
    finally:
        env.db.close()


def test_a_dismissed_video_notice_stays_dismissed_after_a_restart_and_returns_when_its_reason_changes(config: Config):
    def core_with(name: str, **changes) -> Core:
        recorded = profile(name).model_copy(update=changes)
        return Core(
            config,
            registry=without(WAN_5B, LONGCAT, FLF2V, FUN_INP),
            detect=lambda data_dir, host_id="local": recorded.model_copy(update={"host_id": host_id}),
            download_transport=httpx.MockTransport(no_network),
            free_disk=lambda path: FREE_LOCAL,
        )

    def notice(core: Core):
        return core.recommendations().items[0].video_notice

    core = core_with("rtx-8gb-ram-32gb")
    try:
        core.detect_hardware()
        assert notice(core).limit == "ram" and not notice(core).dismissed
        client = TestClient(create_app(core), base_url=BASE_URL)
        response = client.patch(f"{API}/settings", json={"dismissed_video_notice": "ram"})
        assert response.status_code == 200, response.text
        assert response.json()["dismissed_video_notice"] == "ram"
        served = RecommendationList.model_validate(client.get(f"{API}/recommendations").json()).items[0]
        assert served.video_notice is not None and served.video_notice.dismissed
    finally:
        core.close()

    # A restart on the same data directory keeps the dismissal.
    core = core_with("rtx-8gb-ram-32gb")
    try:
        assert notice(core).dismissed
    finally:
        core.close()

    # A GPU with too little VRAM is another reason: the notice shows again.
    host = profile("rtx-8gb-ram-32gb")
    core = core_with("rtx-8gb-ram-32gb", gpus=[host.gpus[0].model_copy(update={"vram_total_mb": 4096})])
    try:
        core.detect_hardware()
        assert notice(core).limit == "vram" and not notice(core).dismissed
    finally:
        core.close()


def test_a_dismissed_video_notice_shows_again_when_its_reason_goes_away_and_returns(config: Config):
    def core_with(name: str) -> Core:
        recorded = profile(name)
        return Core(
            config,
            registry=without(WAN_5B, LONGCAT, FLF2V, FUN_INP),
            detect=lambda data_dir, host_id="local": recorded.model_copy(update={"host_id": host_id}),
            download_transport=httpx.MockTransport(no_network),
            free_disk=lambda path: FREE_LOCAL,
        )

    core = core_with("rtx-8gb-ram-32gb")
    try:
        core.detect_hardware()
        core.update_settings(SettingsPatch(dismissed_video_notice="ram"))
        assert core.recommendations().items[0].video_notice.dismissed
    finally:
        core.close()

    # More RAM: the notice goes away, and so does its dismissal.
    core = core_with("rtx-16gb-ram-64gb")
    try:
        core.detect_hardware()
        assert core.recommendations().items[0].video_notice is None
        assert core.get_settings().dismissed_video_notice is None
    finally:
        core.close()

    # The same reason returns later: the notice shows again.
    core = core_with("rtx-8gb-ram-32gb")
    try:
        core.detect_hardware()
        returned = core.recommendations().items[0].video_notice
        assert returned is not None and returned.limit == "ram" and not returned.dismissed
    finally:
        core.close()


def test_8_gb_vram_with_32_gb_ram_gets_the_wan_5b_model_for_video():
    rec = run("rtx-8gb-ram-32gb")
    picked = choices(rec)
    assert picked["t2v"][0] == WAN_5B and picked["i2v"][0] == WAN_5B
    assert picked["t2i"] == (Z_IMAGE, "bf16", True)
    assert rec.video_notice is None
    assert WAN_5B in {install.model_id for install in rec.installs}


def test_8_gb_vram_with_32_gb_ram_gets_longcat_for_video_when_the_wan_5b_model_is_not_offered():
    rec = run("rtx-8gb-ram-32gb", without(WAN_5B))
    picked = choices(rec)
    assert picked["t2v"][0] == LONGCAT and picked["i2v"][0] == LONGCAT
    assert rec.video_notice is None
