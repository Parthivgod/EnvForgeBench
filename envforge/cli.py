"""EnvForge local CLI (PRD §39).

Minimal stub for the session-1 skeleton: real commands arrive with later phases.
"""

from __future__ import annotations

import typer

app = typer.Typer(help="EnvForge: generate, validate, and evaluate RL environments.")


@app.command()
def version() -> None:
    """Print the EnvForge DSL version supported by this build."""
    from envforge.dsl.versions.v1 import DSL_VERSION

    typer.echo(f"EnvForge DSL {DSL_VERSION}")


if __name__ == "__main__":
    app()
