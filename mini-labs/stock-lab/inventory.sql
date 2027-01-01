-- Dense daily rows are guaranteed by the generator and checked before scoring.
-- The decision is made before opening. Today's sales never enter its forecast.
WITH history AS (
 SELECT *,
        LAG(sold) OVER series AS prior,
        AVG(sold) OVER (PARTITION BY dealer,model ORDER BY day
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS forecast,
        COUNT(*) OVER (PARTITION BY dealer,model ORDER BY day
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS history_n
 FROM daily
 WINDOW series AS (PARTITION BY dealer,model ORDER BY day)
)
SELECT day, dealer, model, promo, opening, sold, lost, prior, forecast,
       opening / NULLIF(forecast,0) AS cover_days,
       MAX(0, CAST(ceil(3 * forecast) AS INTEGER) - opening) AS order_qty
FROM history WHERE history_n = 7
ORDER BY day, dealer, model;

