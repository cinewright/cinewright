-- Cinewright core database, migration 0005: what a calibration result measured (#4).
-- A benchmark measures one capability and, for a clip, one clip length at the model's default resolution. The router
-- and the capability list apply a row only to jobs of that capability and clip length, so a text-to-video measurement
-- of 241 frames does not decide text-to-image jobs or shorter clips. NULL (a row that does not say) applies to every
-- capability or clip length. The unique key stays per host, model, quantization and resolution: a run benchmarks one
-- capability per quantization.

ALTER TABLE calibration_results ADD COLUMN capability TEXT;
ALTER TABLE calibration_results ADD COLUMN frames INTEGER;
