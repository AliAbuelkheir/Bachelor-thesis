CREATE TABLE public.instruments (
    isin text PRIMARY KEY CHECK (length(isin) = 12),
    symbol text NOT NULL,
    name text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('stock', 'etf')),
    currency text NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    listing_date date,
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    last_seen_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE public.daily_prices (
    isin text NOT NULL REFERENCES public.instruments(isin),
    trade_date date NOT NULL,
    open numeric CHECK (open > 0 AND open < 'Infinity'::numeric),
    high numeric CHECK (high > 0 AND high < 'Infinity'::numeric),
    low numeric CHECK (low > 0 AND low < 'Infinity'::numeric),
    close numeric NOT NULL CHECK (close > 0 AND close < 'Infinity'::numeric),
    adjusted_close numeric CHECK (adjusted_close > 0 AND adjusted_close < 'Infinity'::numeric),
    volume bigint CHECK (volume >= 0),
    currency text NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    source text NOT NULL CHECK (source IN ('yahoo', 'egx')),
    source_symbol text NOT NULL,
    has_ohlc boolean GENERATED ALWAYS AS (open IS NOT NULL) STORED,
    fetched_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (isin, trade_date),
    CONSTRAINT coherent_ohlc CHECK (
        (open IS NULL AND high IS NULL AND low IS NULL)
        OR (open IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL
            AND low <= open AND low <= close AND high >= open AND high >= close)
    ),
    CONSTRAINT source_fields CHECK (
        (source = 'yahoo' AND open IS NOT NULL)
        OR (source = 'egx' AND open IS NULL AND adjusted_close IS NULL)
    )
);

CREATE TABLE public.fetch_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    start_date date NOT NULL,
    end_date date NOT NULL CHECK (end_date >= start_date),
    status text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'complete', 'partial', 'failed')),
    summary jsonb NOT NULL DEFAULT '{}'::jsonb
);

-- Backend-only local Postgres writes; no anonymous/authenticated API access.
ALTER TABLE public.instruments ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.daily_prices ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.fetch_runs ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.instruments, public.daily_prices, public.fetch_runs FROM anon, authenticated;
REVOKE ALL ON SEQUENCE public.fetch_runs_id_seq FROM anon, authenticated;
GRANT SELECT ON public.instruments, public.daily_prices, public.fetch_runs TO service_role;
