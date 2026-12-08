-- Supabase / PostgreSQL migration

-- Enable UUID extension if it is not already available
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 1) races
CREATE TABLE IF NOT EXISTS public.races (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    round_number INT NOT NULL,
    season INT NOT NULL,
    circuit_name TEXT NOT NULL,
    total_laps INT NOT NULL,
    pit_loss_green_ms INT NOT NULL DEFAULT 22500,
    pit_loss_sc_ms INT NOT NULL DEFAULT 12000,
    status TEXT NOT NULL DEFAULT 'UPCOMING'
        CHECK (status IN ('UPCOMING', 'LIVE', 'COMPLETED'))
);

-- 2) pre-ingested FastF1 session models for Supabase-first race loading
CREATE TABLE IF NOT EXISTS public.race_sessions (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    race_id UUID NOT NULL REFERENCES public.races(id) ON DELETE CASCADE,
    season INT NOT NULL,
    round_number INT NOT NULL,
    grand_prix TEXT NOT NULL,
    race_key TEXT NOT NULL,
    country TEXT,
    session_type TEXT NOT NULL DEFAULT 'R',
    session_data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (season, round_number)
);

-- 3) user_strategies
CREATE TABLE IF NOT EXISTS public.user_strategies (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    race_id UUID NOT NULL REFERENCES public.races(id) ON DELETE CASCADE,
    driver_number INT NOT NULL,
    starting_compound TEXT NOT NULL,
    pit_plan JSONB NOT NULL,
    submitted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4) simulation_results
CREATE TABLE IF NOT EXISTS public.simulation_results (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    strategy_id UUID NOT NULL UNIQUE REFERENCES public.user_strategies(id) ON DELETE CASCADE,
    simulated_total_time_ms BIGINT,
    real_pitwall_time_ms BIGINT,
    time_delta_ms BIGINT,
    predicted_position INT,
    actual_position INT,
    percentile_rank NUMERIC(5,2),
    blunder_avoided BOOLEAN NOT NULL DEFAULT FALSE,
    ai_summary TEXT
);

-- Optional helpful indexes
CREATE INDEX IF NOT EXISTS idx_races_season_round
    ON public.races(season, round_number);
CREATE INDEX IF NOT EXISTS idx_race_sessions_season_round
    ON public.race_sessions(season, round_number);
CREATE INDEX IF NOT EXISTS idx_race_sessions_race_key
    ON public.race_sessions(season, race_key);

CREATE INDEX IF NOT EXISTS idx_user_strategies_user_id
    ON public.user_strategies(user_id);

CREATE INDEX IF NOT EXISTS idx_user_strategies_race_id
    ON public.user_strategies(race_id);

-- Basic RLS setup
ALTER TABLE public.races ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.race_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.user_strategies ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.simulation_results ENABLE ROW LEVEL SECURITY;

-- Public read access for race metadata and associated strategy/simulation records
DROP POLICY IF EXISTS "races_read_policy" ON public.races;
CREATE POLICY "races_read_policy"
    ON public.races
    FOR SELECT
    USING (true);

DROP POLICY IF EXISTS "race_sessions_read_policy" ON public.race_sessions;
CREATE POLICY "race_sessions_read_policy"
    ON public.race_sessions
    FOR SELECT
    USING (true);

DROP POLICY IF EXISTS "user_strategies_read_policy" ON public.user_strategies;
CREATE POLICY "user_strategies_read_policy"
    ON public.user_strategies
    FOR SELECT
    USING (true);

DROP POLICY IF EXISTS "simulation_results_read_policy" ON public.simulation_results;
CREATE POLICY "simulation_results_read_policy"
    ON public.simulation_results
    FOR SELECT
    USING (true);

-- Optional: restrict writes to authenticated users only
DROP POLICY IF EXISTS "user_strategies_insert_policy" ON public.user_strategies;
CREATE POLICY "user_strategies_insert_policy"
    ON public.user_strategies
    FOR INSERT
    WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "simulation_results_insert_policy" ON public.simulation_results;
CREATE POLICY "simulation_results_insert_policy"
    ON public.simulation_results
    FOR INSERT
    WITH CHECK (EXISTS (
        SELECT 1
        FROM public.user_strategies us
        WHERE us.id = strategy_id
          AND us.user_id = auth.uid()
    ));

GRANT SELECT ON public.race_sessions TO anon, authenticated, service_role;
GRANT ALL ON public.race_sessions TO service_role;
GRANT ALL ON public.races TO service_role;

NOTIFY pgrst, 'reload schema';
