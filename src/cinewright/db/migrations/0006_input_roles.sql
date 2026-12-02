-- Cinewright core database, migration 0006: input roles (#138).
-- `JobRequest.inputs` items became objects with the asset and its role. Every earlier input was the start image of an
-- image-to-video job (or the input image of an image-to-image job), so stored requests name each one as `start`.

UPDATE jobs
SET request = json_set(
    request,
    '$.inputs',
    (SELECT json_group_array(json_object('sha256', value, 'role', 'start')) FROM json_each(jobs.request, '$.inputs'))
)
WHERE json_array_length(request, '$.inputs') > 0 AND json_type(request, '$.inputs[0]') = 'text';
