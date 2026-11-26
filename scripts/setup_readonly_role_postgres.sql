-- Read-only role for the pipeline (PostgreSQL). Run as a superuser, adjust names/schema.
CREATE ROLE t2sql_ro LOGIN PASSWORD 'change-me';
ALTER ROLE t2sql_ro SET default_transaction_read_only = on;
ALTER ROLE t2sql_ro SET statement_timeout = '10s';
ALTER ROLE t2sql_ro SET idle_in_transaction_session_timeout = '15s';
ALTER ROLE t2sql_ro CONNECTION LIMIT 20;
GRANT CONNECT ON DATABASE mydb TO t2sql_ro;
GRANT USAGE ON SCHEMA public TO t2sql_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO t2sql_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO t2sql_ro;
-- Optional: hide sensitive columns by granting column-level SELECT instead of table-level SELECT.
