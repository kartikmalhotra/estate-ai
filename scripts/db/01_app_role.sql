-- Creates the least-privilege role the application connects as.
--
-- This matters: a PostgreSQL superuser (and, without FORCE, a table owner)
-- bypasses row-level security completely, which would make the tenant
-- isolation policies decorative. Migrations run as the owner; the API and
-- worker must not.
--
-- Run automatically by the postgres image on first initialisation. For a
-- managed database, run it once by hand and set a real password.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'estate_app') THEN
        CREATE ROLE estate_app LOGIN PASSWORD 'estate_app' NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE estate TO estate_app;
