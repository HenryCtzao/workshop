-- A single, append-only station log. Messages may arrive in any order.
CREATE TABLE IF NOT EXISTS events (
  event_id TEXT PRIMARY KEY,
  station TEXT NOT NULL,
  lot TEXT NOT NULL,
  unit TEXT NOT NULL,
  attempt INTEGER NOT NULL CHECK(attempt BETWEEN 1 AND 10000),
  kind TEXT NOT NULL CHECK(kind IN ('scan','review')),
  revision INTEGER NOT NULL,
  at_utc TEXT NOT NULL,
  model TEXT,
  score REAL,
  cutoff REAL,
  defect INTEGER,
  UNIQUE(station,lot,unit,attempt,kind,revision),
  CHECK((kind='scan' AND revision=0 AND model IS NOT NULL AND score IS NOT NULL
         AND cutoff IS NOT NULL AND defect IS NULL)
     OR (kind='review' AND revision>0 AND model IS NULL AND score IS NULL
         AND cutoff IS NULL AND defect IS NOT NULL AND defect IN(0,1)))
) STRICT;

CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'Use a new revision'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'Append-only ledger'); END;

CREATE TRIGGER IF NOT EXISTS check_order BEFORE INSERT ON events
WHEN EXISTS (
  SELECT 1 FROM events e
  WHERE e.station=NEW.station AND e.lot=NEW.lot AND e.unit=NEW.unit
    AND ((e.attempt=NEW.attempt AND
          ((e.revision<NEW.revision AND e.at_utc>NEW.at_utc)
        OR (e.revision>NEW.revision AND e.at_utc<NEW.at_utc)))
      OR (e.kind='scan' AND NEW.kind='scan' AND
          ((e.attempt<NEW.attempt AND e.at_utc>NEW.at_utc)
        OR (e.attempt>NEW.attempt AND e.at_utc<NEW.at_utc))))
)
BEGIN SELECT RAISE(ABORT, 'Contradictory event timestamps'); END;

-- A later revision supersedes an earlier one even if it arrived first.
CREATE VIEW IF NOT EXISTS inspections AS
WITH review AS (
  SELECT *,row_number() OVER(PARTITION BY station,lot,unit,attempt ORDER BY revision DESC) AS rn
  FROM events WHERE kind='review'
)
SELECT s.station,s.lot,s.unit,s.attempt,s.model,s.score,s.cutoff,s.at_utc,
       s.score>=s.cutoff AS alarm,r.defect,r.revision,
       -- UTC 00:00 and 12:00 correspond to 08:00 and 20:00, UTC+08:00.
       substr(s.at_utc,1,10)||CASE WHEN substr(s.at_utc,12,2)<'12' THEN ' 08:00' ELSE ' 20:00' END AS shift
FROM events s LEFT JOIN review r
  ON (s.station,s.lot,s.unit,s.attempt)=(r.station,r.lot,r.unit,r.attempt) AND r.rn=1
WHERE s.kind='scan';

-- Do not project the last manual judgement onto a newer, unreviewed attempt.
CREATE VIEW IF NOT EXISTS current_units AS
WITH x AS (
  SELECT *, row_number() OVER(PARTITION BY station,lot,unit ORDER BY attempt DESC) AS rn,
       min(attempt) OVER(PARTITION BY station,lot,unit) AS first_seen,
       count(*) OVER(PARTITION BY station,lot,unit) AS attempts_seen
  FROM inspections
)
SELECT *, CASE WHEN first_seen<>1 OR attempts_seen<>attempt THEN 'incomplete'
               WHEN defect IS NULL THEN 'pending'
               WHEN defect THEN 'defect' ELSE 'ok' END AS state
FROM x WHERE rn=1;

-- One original observation per unit and station regardless of repeats.
CREATE VIEW IF NOT EXISTS shifts AS
SELECT station,model,cutoff,shift,count(*) AS n,sum(alarm) AS alerts,
       count(defect) AS reviewed,coalesce(sum(defect),0) AS confirmed,
       sum(CASE WHEN alarm=1 AND defect=1 THEN 1 ELSE 0 END) AS tp,
       sum(CASE WHEN alarm=1 AND defect=0 THEN 1 ELSE 0 END) AS fp,
       sum(CASE WHEN alarm=0 AND defect=1 THEN 1 ELSE 0 END) AS fn,
       sum(CASE WHEN alarm=0 AND defect=0 THEN 1 ELSE 0 END) AS tn
FROM inspections WHERE attempt=1 GROUP BY station,model,cutoff,shift;
