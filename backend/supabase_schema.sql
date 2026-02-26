-- ============================================================
-- Digital Twin Safety Platform — Supabase Schema
-- Run this in the Supabase SQL Editor (dashboard > SQL Editor)
-- ============================================================

-- ── safety_logs ───────────────────────────────────────────────────────────────
-- Single table for all event types.  event_type discriminates rows:
--   'violation'   PPE non-compliance
--   'attendance'  check_in / presence / check_out
--   'hoi_action'  HICO-DET / V-COCO human-object interaction label

create table if not exists public.safety_logs (
  id                  uuid        primary key default gen_random_uuid(),
  frame_id            text,                          -- FrameAnalysisResult.frame_id
  event_id            text        not null,
  event_type          text        not null,          -- violation | attendance | hoi_action
  worker_id           text,
  wallet_address      text,
  camera_id           text,
  timestamp_utc       timestamptz not null default now(),
  -- violation fields
  violation_type      text,
  score_delta         integer,
  -- attendance fields
  attendance_event    text,                          -- check_in | presence | check_out
  -- hoi_action fields
  action_label        text,                          -- e.g. swinging_hammer
  object_label        text,
  -- common spatial + evidence fields
  confidence          float8,
  person_box          jsonb,                         -- {x1,y1,x2,y2}
  related_object_box  jsonb,
  ppe_status          jsonb,                         -- {has_helmet,has_vest,has_shoes,…}
  evidence_url        text,                          -- Supabase Storage signed / public URL
  metadata            jsonb       default '{}',
  created_at          timestamptz default now()
);

-- Index most common query patterns
create index if not exists safety_logs_event_type_idx  on public.safety_logs(event_type);
create index if not exists safety_logs_worker_id_idx   on public.safety_logs(worker_id);
create index if not exists safety_logs_camera_id_idx   on public.safety_logs(camera_id);
create index if not exists safety_logs_timestamp_idx   on public.safety_logs(timestamp_utc desc);
create index if not exists safety_logs_frame_id_idx    on public.safety_logs(frame_id);

-- Row-level security (service-role key bypasses this automatically)
alter table public.safety_logs enable row level security;

-- Allow service role full access (the backend uses the service key)
create policy "service role full access"
  on public.safety_logs
  as permissive
  for all
  to service_role
  using (true)
  with check (true);

-- Enable realtime so Supabase Realtime channels receive INSERT events
alter publication supabase_realtime add table public.safety_logs;


-- ── Attendance summary view ───────────────────────────────────────────────────

create or replace view public.daily_attendance as
select
  worker_id,
  camera_id,
  date_trunc('day', timestamp_utc) as day,
  min(case when attendance_event = 'check_in'  then timestamp_utc end) as checked_in_at,
  max(case when attendance_event = 'check_out' then timestamp_utc end) as checked_out_at,
  count(case when attendance_event = 'presence' then 1 end)             as presence_pings
from   public.safety_logs
where  event_type = 'attendance'
group  by worker_id, camera_id, date_trunc('day', timestamp_utc);


-- ── Violation summary view ────────────────────────────────────────────────────

create or replace view public.recent_violations as
select
  worker_id,
  violation_type,
  camera_id,
  confidence,
  evidence_url,
  timestamp_utc
from   public.safety_logs
where  event_type = 'violation'
order  by timestamp_utc desc;


-- ── Supabase Storage bucket ───────────────────────────────────────────────────
-- Create this in Dashboard → Storage → New bucket:
--
--   Name   : safety-evidence
--   Public : OFF  (images served via 24 h signed URLs)
--   File size limit : 50 MB
--   Allowed MIME types : image/jpeg,image/png,image/webp
--
-- Or run the Storage API call via the Supabase Management API if you prefer.
