-- Read-only user for the pipeline (MySQL 8). Run as an admin, adjust names.
CREATE USER 't2sql_ro'@'%' IDENTIFIED BY 'change-me'
  WITH MAX_USER_CONNECTIONS 20 MAX_QUERIES_PER_HOUR 0;
GRANT SELECT ON mydb.* TO 't2sql_ro'@'%';
-- Per-statement cap is also set by the adapter (SET SESSION MAX_EXECUTION_TIME), which applies to SELECT only.
