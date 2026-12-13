"""Command-line tasks: ``flask --app causalguard <command>``."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import click
from werkzeug.security import generate_password_hash

from .db import connection, init_db, utcnow


def register(app) -> None:
    @app.cli.command("init-db")
    def init_db_command():
        """Create the database tables (safe to run more than once)."""
        init_db(app.config["DATABASE"])
        click.echo(f"Database ready at {app.config['DATABASE']}")

    @app.cli.command("create-admin")
    @click.option("--email", prompt=True)
    @click.option("--name", prompt=True)
    @click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True)
    def create_admin(email: str, name: str, password: str):
        """Create a team account that can read the contact inbox, or promote an existing one."""
        from .api.accounts import password_problem, validate_email
        clean = validate_email(email)
        if not clean:
            raise click.ClickException("That does not look like an email address.")
        with connection(app.config["DATABASE"]) as conn:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (clean,)).fetchone()
            if existing:
                conn.execute("UPDATE users SET role = 'admin' WHERE id = ?", (existing["id"],))
                click.echo(f"{clean} already had an account and is now an admin.")
                return
            problem = password_problem(password, clean)
            if problem:
                raise click.ClickException(problem)
            conn.execute(
                "INSERT INTO users (email, name, password_hash, role, created_at) VALUES (?, ?, ?, 'admin', ?)",
                (clean, name.strip()[:80] or "Admin",
                 generate_password_hash(password, method=app.config["PASSWORD_HASH_METHOD"]), utcnow()))
        click.echo(f"Admin account created for {clean}.")

    @app.cli.command("purge-anonymous")
    @click.option("--days", default=None, type=int, help="Delete private runs from visitors older than this.")
    def purge_anonymous(days):
        """Delete old runs that belong to visitors who never created an account."""
        days = days if days is not None else app.config["ANONYMOUS_RUN_RETENTION_DAYS"]
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with connection(app.config["DATABASE"]) as conn:
            runs = conn.execute("DELETE FROM runs WHERE user_id IS NULL AND is_public = 0 AND created_at < ?",
                                (cutoff,)).rowcount
            jobs = conn.execute("DELETE FROM jobs WHERE status NOT IN ('queued', 'running') AND created_at < ?",
                                (cutoff,)).rowcount
        click.echo(f"Removed {runs} anonymous runs and {jobs} finished job records older than {days} days.")
