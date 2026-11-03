# EGX Data Agent: full test and code review

Tested September 28, 2026. **The Docker path runs, but the dataset is not ready
for use.** Three blocking code findings remain. No production Python or SQL was
changed during this review; the changes are validation evidence and documentation.

## Scope and method

Reviewed the new `market-data/` implementation against the original request,
`PLAN.md`, and the repository's YAGNI/isolation/timeout rules. Existing changes in
other directories were excluded. Tested the actual Docker image and separate
Supabase project, using the default 2000-01-01 through 2026-09-27 window and all
259 discovered instruments.

Chrome was unavailable to computer use. Public pages were inspected in Codex's
in-app browser instead. The browser checks covered official EGX stock details,
the ETF listing/details, and Yahoo's CIB historical table. A frozen public EGX
quote snapshot extended the comparison to all 259 discovered securities.

## Blocking findings

### P1 — Prefer verified prices over merely populated OHLC fields

Location: `sources.py:353–359`.

`fetch_prices()` inserts Yahoo first and uses `setdefault` for EGX. A Yahoo row
therefore wins whenever its values satisfy the basic OHLC inequalities, even
when the official same-date close and traded volume contradict it. The full
run persisted these actual September 27 results:

| Security | Stored close | Stored volume | Official EGX close | Official volume |
| --- | ---: | ---: | ---: | ---: |
| POUL.CA | 38.20 | 0 | 9.53 | 15,368,162 |
| ORAS.CA | 71.05 | 0 | 809.00 | 48,401 |

Both stored rows have identical open/high/low/close and `has_ohlc = true`.
The official values were independently read on the EGX stock-detail pages.
The agent's EGX history adapter also returned those correct values, so their
absence from storage is a source-selection defect, not lack of access.

The same unconditional merge also combines incompatible historical adjustment
bases. CIB's stored series changes from EGX 117.80 on 2025-12-08 to Yahoo
106.70 on 2025-12-09: an apparent **−9.42%** daily return. The official EGX
series is 117.80 to 117.37, or **−0.37%**. Several surrounding Yahoo prices are
the official price divided by 1.1; Yahoo's browser table shows an 11:10 split
on December 17. Separating `adjusted_close` does not make Yahoo's other price
fields an unadjusted series.

Required correction: reconcile overlapping closes and price bases before
merging. Flag disagreements and preserve the authoritative close as incomplete
when OHLC cannot be verified. Do not infer that a fully populated row is more
accurate. Include current stale-quote and split-era cases in regression tests.

Evidence: `validation/current-price-conflicts.json` and
`validation/split-comparison.json`.

### P1 — Allow an explicit correction of an invalid stored OHLC row

Location: `store.py:69–75`.

The upsert condition rejects every incoming close-only row when a populated
OHLC row already exists. Fixing source selection alone therefore leaves the
existing incorrect prices in place. A rollback-only test using the real POUL
row attempted to store the official 9.53 close and 15,368,162 volume: the method
reported **zero rows written**, retaining Yahoo's 38.20 close.

Required correction: distinguish an ordinary incomplete-provider response from
a verified correction that invalidates the existing row. Support that explicit
correction and repair affected stored data. Keep protection against accidental
quality loss during a temporary provider outage. Test both cases.

### P1 — Verify actual host bindings before leaving local services running

Location: `run.py:89–104`.

The runner validates a Docker network option, but not the resulting published
ports. In this Windows Docker Desktop run, the option was correctly set to
`127.0.0.1`, yet the database published on `0.0.0.0:55432` and `[::]:55432`.
Windows also reported wildcard listeners for API/Studio ports 55431 and 55433.
A TCP connection to port 55432 through this computer's non-loopback address
succeeded. Access from another computer was not tested.

These services use local development credentials. The network option does not
establish the localhost isolation promised by the plan and README on this
runtime. Docker's [port-publishing documentation](https://docs.docker.com/engine/network/port-publishing/)
requires an explicit localhost host binding to restrict published access.

Required correction: create explicit localhost host bindings and inspect the
actual container/host bindings after startup. Fail closed for this project if
the requirement is not met; checking network metadata alone is insufficient.

The test stack was stopped after validation. Its database volume is retained,
and no listeners remain on 55431–55433. Other projects were left running.

## Runtime and database results

| Check | Result |
| --- | --- |
| Full default Docker invocation | Finished; exit 2 (`partial`) |
| Agent start/end, Cairo | 14:09:58–14:21:42; about 11m 44s |
| Catalog | 258 stocks and 1 ETF; 242 EGP and 17 USD instruments |
| Instruments with prices | 222 of 259 |
| Instruments with no history | 37; all retained in the catalog and reported failed |
| Stored rows | 986,900 |
| Rows with OHLC fields | 765,341 |
| Close-only rows | 221,559 |
| Stored date range | 2000-11-27 through 2026-09-27 |
| Invalid bounds/nonpositive prices/unfinished-session rows | 0 in the SQL audit |
| Tests | 39 passed, including all 4 actual database tests; no skips |
| Lint, dependency consistency, Compose configuration | Passed |
| Database restart count during the test | 0 |

The 222 instrument outcomes were all partial; none qualified as a complete
full-window fetch. A successful container run is not a claim of complete or
accurate historical coverage.

The database tests exercised idempotent upserts, protection against ordinary
partial downgrades, invalid-OHLC constraints, anonymous-role denial, and the
single-writer advisory lock. Tests roll back their writes; no fixture rows
remained.

An actual second Docker agent was rejected while the main run held the lock.
A subsequent unknown-symbol invocation exited 1 and recorded a failed run
with zero price writes. A repeated September fetch for CIB, Abu Qir, and the
ETF updated 57 rows without increasing the table count or changing their price
values. The before/after price fingerprint was
`94e9d195bd475a9f12c79bceea531140`.

## Comparison against real market data

### Market-wide latest-quote comparison

Compared each stored latest row with the official catalog's latest quote,
using a 0.0001 price tolerance for Yahoo floating-point representation:

| Result | Securities |
| --- | ---: |
| Date, close, volume, and currency agree | 208 |
| No stored history | 37 |
| Same date, incorrect close | 2 |
| Latest date differs from the official last trade | 12 |

Categories are exclusive: date differences are counted before price or volume
differences. Thus this is not a count of every differing field. No additional
volume/currency-only mismatches were found among matching-date/close rows.

Date discrepancies: DCCC, DEIN, EGSA, EPPK, SPHT, GPPL, ICLE, MMAT, MEGM,
NDRL, CCAPP, and SAIB. Eleven have later zero-volume Yahoo rows; MMAT is stale
at September 20 versus the official September 27. These need explicit quality
handling, not an assumption that the maximum vendor date is the last real trade.

The NileSat browser check illustrates this: EGX reports September 24, USD 9.00,
and volume 220. That exact row is stored, but Yahoo also contributes a September
27 row at USD 9.00 with zero volume and `has_ohlc = true`.

### Browser spot checks

The [official EGX stock pages](https://beta.egx.com.eg/en/listed/stocks) and
[ETF page](https://beta.egx.com.eg/en/listed/etfs) showed these September 27
values; stored date, close, volume, and currency all agreed:

| Security | Close, EGP | Volume |
| --- | ---: | ---: |
| CIB | 128.74 | 1,116,302 |
| Abu Qir | 87.63 | 529,865 |
| EGX30 ETF | 61.32 | 50,202 |

All 19 September CIB records were compared with the visible
[Yahoo historical table](https://finance.yahoo.com/quote/COMI.CA/history/).
Fifteen valid OHLC rows matched all displayed price fields to two decimals and
volume exactly. Four Yahoo rows were internally inconsistent and were correctly
replaced with EGX close/volume and NULL open/high/low/adjusted-close:

| Date | Yahoo inconsistency |
| --- | --- |
| September 1 | Open 136.30 below low 137.02 |
| September 13 | Open 138.17 above high 137.90 |
| September 20 | Open 132.50 below low 132.62 |
| September 27 | Open 128.20 below low 128.50 |

These checks verify ingestion against the displayed vendor data; Yahoo's page
is not an independent second vendor for Yahoo OHLC. EGX corroborates close and
volume, but the inspected EGX history feed does not provide independent OHLC.

## Standards and specification assessment

The implementation keeps HTTP, persistence, orchestration, and Docker startup
separate with small functions/classes, without a scheduler, queue, LLM, or
provider framework. It preserves the other project paths. Timeouts, explicit
currency, transactions, run summaries, and partial failures are present and
tested. Those abstractions fit the requested first stage.

The original full-OHLC objective is still unmet. In particular, the ETF has
1,862 stored close/volume observations and **zero full OHLC rows**. The 37 missing
histories and 221,559 partial observations are disclosed rather than fabricated,
but disclosure alone does not satisfy that coverage requirement. The current
tests also miss the three runtime/data-integrity defects identified above.

Missing histories: ACFR, ACTF, ALXD, AMII, ANCC, BONY, EEPM, EFAC, EGCN, EGOT,
ELAB, ENHD, ENPI, GEOS, GOUR, GPIM, GROV, HALN, KNGC, KORA, MITR, MLIC, MMHC,
NAPR, NBCC, NFCI, NMIN, OCAP, PMSC, POCO, SEIGA, SIDC, SIEG, SINA, UBEE, VALU,
and YAYT (all `.CA`).

## Saved evidence and reproduction

- `validation/browser-reference.json`: manually observed page values.
- `validation/official-latest.json`: frozen official quotes for all 259 securities.
- `validation/current-price-conflicts.json`: actual conflicting database/EGX rows.
- `validation/split-comparison.json`: historical price-basis discrepancy.
- `validation/audit.py`: read-only database audit against the frozen references.
- `validation/audit-before-repeat.json` and `validation/audit-final.json`: local
  detailed results, including all per-instrument run outcomes; ignored by Git.
- `validation/tests.log` and `validation/full-run.*.log`: local test/run output;
  ignored by Git.

Once the binding defect is fixed and this retained database is running,
`python validation/audit.py` reproduces the comparison using the local database
port 55432. Use the directory's virtual environment with dependencies installed.
The references are dated snapshots, so future price corrections may legitimately
change the comparison. This audit does not prove every historical row accurate.

## Follow-up: why these bugs happened

Investigated on September 28 using captured real records, fresh Yahoo responses,
an isolated database, the pinned Supabase CLI source, and disposable Docker
networks. The production implementation and retained market-data database were
not changed. Diagnostic resources were removed after each probe.

### 1. Field completeness was mistaken for correctness

The bad values originate in Yahoo's response. A fresh request confirmed the
correct Reuters symbols, CAI exchange, and EGP currency for both securities;
there is no currency conversion or ticker substitution creating these values.

- ORAS: the last nonzero-volume observation in the requested history is
  2021-10-17, close 71.05000305175781. The final 85 rows, beginning 2026-06-01,
  all repeat that price in open/high/low/close with zero volume.
- POUL: the last nonzero-volume row is 2026-09-21, close 38.20000076293945.
  The final four rows, September 22–27, repeat that close with zero volume.

This establishes stale/repeated vendor values. It does not establish the
internal reason Yahoo failed to update them. In particular, no POUL split event
was returned in the queried Yahoo corporate-action data, so a particular split
explanation for POUL must not be assumed just from the price ratio.

`Bar` validates positivity, finite numbers, OHLC inequalities, and nonnegative
volume. An old flat quote with zero volume passes every one of those checks.
`complete` then means only that open is populated. `fetch_prices()` treats that
as sufficient to prefer Yahoo, without comparing the already-fetched EGX close
or volume and without reporting their disagreement.

A replay with one Yahoo row and one EGX row reproduces the error in milliseconds.
Reversing only their priority produces the official prices, demonstrating that
parsing, precision, time zones, and the database are not needed to trigger this
failure. Reversing priority globally is a diagnostic control, not a complete
fix: it would discard usable OHLC everywhere.

The historical CIB discrepancy is another consequence of accepting provider
values without establishing a common price basis. Yahoo's corporate-action API
confirms an 11:10 split on 2025-12-17. The observed Yahoo/EGX ratio of 1/1.1 on
several preceding dates is consistent with different split-adjustment bases.
The adapter does not track that basis; `adjusted_close` being a separate field
does not prove the other Yahoo fields are unadjusted. A safe reconciliation must
not manufacture prices from an inferred ratio.

### 2. The same mistaken quality rule was repeated in persistence

The upsert allows an update only when:

```sql
daily_prices.open IS NULL OR EXCLUDED.open IS NOT NULL
```

For an existing bad Yahoo row and a correct EGX close-only row, both conditions
are false. PostgreSQL deliberately skips the update. This is not a connection,
RLS, constraint, or transaction failure.

An isolated database containing the real schema reproduced the skipped POUL
correction. With the same database role, transaction, and constraints, an
explicit SQL correction succeeded at 9.53. The transaction was rolled back.
That isolates the cause to our upsert predicate. Source selection and storage
currently both impose precedence rules, so changing only one cannot repair the
existing dataset. The fix needs an explicit distinction between an incomplete
refresh and a verified invalidation/correction.

### 3. A network option was treated as a verified host boundary

The runner configures and checks the bridge network's default binding option.
The pinned Supabase CLI publishes ports without an explicit host IP: this is
visible in the inspected database container and the
[API service builder](https://github.com/supabase/cli/blob/v2.117.0/apps/cli/src/commands/start/services/kong.service.ts#L325).

A direct Docker reproduction, without Supabase, gave these results on this host:

| Fresh bridge network requests localhost | Published host IP | Connection through this host's non-loopback address |
| --- | --- | --- |
| Port publication inherits the network default | `0.0.0.0` and `::` | Succeeds |
| Port publication explicitly uses `127.0.0.1` | `127.0.0.1` | Fails, as required |

Both used the same cached image and a disposable empty TCP listener. Repeating
on a newly created network rules out a stale project network and Supabase's
container-start ordering. Explicit host binding also worked for the disposable
Postgres correction test.

The application-level cause is relying on network metadata while leaving the
published host IP unspecified. The exact Docker Desktop internal reason for
ignoring this bridge default has not been established; the experiment does not
justify claiming that every Windows Docker installation behaves this way.
Explicit port bindings and a post-start check are the verified direction for a
fix. No machine-wide Docker setting was changed.

### Why all 39 existing tests passed

The tests implemented the chosen rules faithfully, but those rules were wrong
for conflicting data:

- `test_full_ohlc_wins_and_fallback_fills_other_dates` explicitly expects Yahoo
  close 11 to beat EGX close 5. It does not ask whether either is correct.
- `test_upsert_idempotence_and_quality_precedence` explicitly expects the later
  partial correction to write zero rows. It has no verified-correction case.
- The raw/adjusted-price test checks two separate fields with fixture values;
  it does not verify their real corporate-action basis.
- The network tests mock a dictionary containing the requested bridge option.
  They never inspect a running container's published IPs or attempt a connection
  through a non-loopback address.

The new probes intentionally fail against the current implementation and are
kept outside the normal test suite. From `market-data/`:

```powershell
# Offline replay of the source-selection failure; database case is skipped.
.\.venv\Scripts\python.exe -m unittest discover -s validation -p reproduce_bugs.py -v

# Real migration + Store code in a temporary localhost-only database; auto cleanup.
.\.venv\Scripts\python.exe validation/diagnose_database.py

# Fresh-network A/B test with actual connections; auto cleanup.
.\.venv\Scripts\python.exe validation/diagnose_network.py
```

Observed results: two replay failures (POUL/ORAS), one database correction
failure, successful control corrections, and a failed inherited-binding check
alongside a successful explicit-localhost control. See
`validation/provider-diagnosis.json`, `validation/network-diagnosis.json`, and
the locally retained `validation/diagnosis-db.log`.

The ETF's missing OHLC is a separate coverage limitation: the configured EGX
history adapter receives close/volume only, and the Yahoo history attempt
returned no usable historical OHLC. Fixing merge, correction, and binding bugs
will not create those unavailable fields.

## Alpha Vantage provider test — 2026-09-28

Ran 21 authenticated, read-only requests with the user-provided key. The key
is stored in the Git-ignored `market-data/.env`, excluded from the Docker build
context, and omitted from the evidence file. No database records were changed.

- Controls passed: IBM returned 100 daily OHLCV bars; Tesco symbol search
  returned matches. Requests reached the provider and the key was accepted.
- Thirteen EGX-oriented searches covered company names, short tickers, and
  `Egypt`. None returned an Egyptian-market listing. CIB's company-name search
  returned `CIBEY`, `CMGGF`, and `CBKD.LON`, representing US/UK listings in USD.
- Daily requests for `COMI.CA`, `ABUK.CA`, `ORAS.CA`, `POUL.CA`, `EGSA.CA`, and
  `EGX30ETF.CA` each returned HTTP 200 with an `Error Message` containing
  `Invalid API call`, rather than a daily time series.
- No credential, quota, or transport errors were returned during this run.

Conclusion: Alpha Vantage did not provide usable EGX data for any of the six
sample instruments. Do not integrate it as the EGX provider based on these
results. This is a finding about the tested searches and symbol candidates,
not proof that every possible Egyptian listing is absent. Foreign listings
must not substitute for EGX prices. Price accuracy and corporate-action
handling could not be assessed because no EGX bars were returned.

Evidence: `validation/alpha-vantage-authenticated.json` retains the exact
request parameters without the API key, response bodies, and timestamps.
The earlier `validation/alpha-vantage-demo.json` records the separate demo-key
restriction; that restriction is not the outcome of the authenticated test.
