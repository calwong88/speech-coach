"""Practise in the browser. Run: python -m speech_coach.web, then use PUBLIC_URL"""

import os
import shutil
import threading
from dataclasses import asdict, fields
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import gradio as gr
import pandas as pd
import uvicorn
from dotenv import load_dotenv

from speech_coach.auth import make_checker
from speech_coach.cli import parse_args
from speech_coach.coach import Coach, CoachError
from speech_coach.compare import comparison_table
from speech_coach.habits import practice_days, streak_summary
from speech_coach.history import file_sha256, load_history
from speech_coach.oidc import (
    FORCE_REAUTH,
    REQUIRED_ACR,
    LoginRejected,
    OidcConfig,
    check_identity,
    load_oidc_config,
    session_identity,
)
from speech_coach.practice import (
    RECORDINGS,
    analyze_attempt,
    coach_attempt,
    new_recording_path,
    save_attempt,
)
from speech_coach.progress import SessionPoint, session_points, trend_summary
from speech_coach.questions import (
    DEFAULT_QUESTION,
    load_questions,
    resolve,
    targets_by_category,
)
from speech_coach.report import format_feedback, format_scorecard
from speech_coach.transcriber import Transcriber

if TYPE_CHECKING:
    from fastapi import FastAPI

BANK = load_questions()
TARGETS = targets_by_category(BANK)
CATEGORIES = ["any", *sorted({q.category for q in BANK})]
LOCAL = "Local (private)"
CLAUDE = "Claude API (name and employer redacted)"
SESSION_MAX_AGE_S = 8 * 60 * 60  # sign in again after 8 hours


def load_coaches(args) -> dict[str, Coach]:
    """The local coach always; Claude only if its key and SDK are available (fail closed)."""
    coaches = {LOCAL: Coach(think=args.think)}
    try:
        from speech_coach.api_coach import (
            ApiCoach,  # load the API SDK only if it can be used
        )

        coaches[CLAUDE] = ApiCoach()
    except (ImportError, CoachError) as error:
        print(f"(Claude coach not available: {error})")
    return coaches


def build_app(
    transcriber: Transcriber,
    coaches: dict[str, Coach],
    default_coach: str,
    logout_url: str | None = None,
) -> gr.Blocks:
    def random_question(category: str) -> str:
        return resolve("r" if category == "any" else f"r {category}", BANK).text

    def show_progress(category: str):
        records = load_history()  # read the file once, use it twice
        points = session_points(records, None if category == "any" else category, TARGETS)
        columns = [f.name for f in fields(SessionPoint)]
        table = pd.DataFrame([asdict(p) for p in points], columns=columns)
        # Gradio reads times with no time zone as UTC, which would show every session hours early.
        table["when"] = pd.to_datetime([p.when.astimezone() for p in points], utc=True)
        summary = streak_summary(practice_days(records), date.today()) + "\n\n" + trend_summary(points)
        return summary, table, table, table, table

    def review(audio_path, question_text, coach_label, previous, previous_question, saved_audio):
        if not audio_path:
            yield "Record an answer first.", "", previous, previous_question, saved_audio
            return
        coach = coaches[coach_label]
        question = resolve(question_text, BANK)
        if question.text != previous_question:
            previous = None  # a new question: nothing to compare against

        # The recording stays in the audio box, so pressing the button again would
        # save the same answer twice. Recognise it by its contents.
        fingerprint = file_sha256(Path(audio_path))
        repeat = fingerprint == saved_audio
        if repeat:
            wav = Path(audio_path)  # analyze it again, but don't keep a second copy
        else:
            RECORDINGS.mkdir(parents=True, exist_ok=True)
            wav = new_recording_path()
            shutil.copy(audio_path, wav)  # keep it with your other recordings

        # Step 1: the scorecard, shown straight away.
        attempt = analyze_attempt(question, wav, transcriber)
        a = attempt.analysis
        notes = "".join(f"({note})\n" for note in attempt.notes)
        scorecard = (
            f"Question ({question.category}): {question.text}\n\n{notes}"
            + format_scorecard(a.annotated, a.metrics, a.pauses, question.target_s)
        )
        waiting = (
            f"{coach_label} is reviewing your answer..." if attempt.coachable else ""
        )
        yield scorecard, waiting, previous, previous_question, saved_audio

        # Step 2: coach. Step 3: save, but only a new recording.
        shown = len(attempt.notes)
        coach_attempt(attempt, coach)
        if not repeat:
            save_attempt(attempt, coach)
        parts = [f"Coach: {coach_label}"] + [
            f"({note})" for note in attempt.notes[shown:]
        ]
        if attempt.feedback:
            parts.append(format_feedback(attempt.feedback, attempt.problems))
        if repeat:
            parts.append("(Same recording as last time: feedback only, not saved again.)")
            yield scorecard, "\n\n".join(parts), previous, previous_question, saved_audio
            return
        stats = attempt.stats
        if stats and previous:
            parts.append(
                "=== Compared with your last attempt ===\n"
                + comparison_table(previous, stats)
            )
        parts.append("(Saved to your history.)")
        yield scorecard, "\n\n".join(parts), stats or previous, question.text, fingerprint

    with gr.Blocks(title="Speech Coach", analytics_enabled=False) as app:
        gr.Markdown("# Speech Coach")
        if logout_url:
            gr.Button("Sign out", link=logout_url, size="sm")

        with gr.Tab("Practice"):
            with gr.Row():
                category = gr.Dropdown(CATEGORIES, value="any", label="Category")
                random_button = gr.Button("Random question")
            question_box = gr.Textbox(
                DEFAULT_QUESTION, label="Question (pick one, or type your own)"
            )
            coach_choice = gr.Radio(list(coaches), value=default_coach, label="Coach")
            audio = gr.Audio(
                sources=["microphone"], type="filepath", label="Your answer"
            )
            submit = gr.Button("Get feedback", variant="primary")
            scorecard_box = gr.Textbox(label="Scorecard", lines=16)
            coach_box = gr.Textbox(label="Coach", lines=14)
            previous_stats = gr.State(None)
            previous_question = gr.State("")
            saved_audio = gr.State("")  # fingerprint of the last answer saved to history

            random_button.click(random_question, inputs=category, outputs=question_box)
            submit.click(
                review,
                inputs=[
                    audio,
                    question_box,
                    coach_choice,
                    previous_stats,
                    previous_question,
                    saved_audio,
                ],
                outputs=[scorecard_box, coach_box, previous_stats, previous_question, saved_audio],
            )

        with gr.Tab("Progress"):
            with gr.Row():
                progress_category = gr.Dropdown(
                    CATEGORIES, value="any", label="Category"
                )
                refresh_button = gr.Button("Refresh")
            summary_box = gr.Textbox(label="Your progress", lines=9)
            score_plot = gr.LinePlot(
                x="when", y="score", title="Delivery score (0-100)", y_lim=[0, 100]
            )
            fillers_plot = gr.LinePlot(
                x="when", y="fillers_per_minute", title="Fillers per minute"
            )
            pausing_plot = gr.LinePlot(
                x="when", y="pause_pct", title="Time pausing (%)"
            )
            long_plot = gr.LinePlot(
                x="when", y="long_pauses", title="Long pauses (2 s or more)"
            )

            progress_outputs = [summary_box, score_plot, fillers_plot, pausing_plot, long_plot]
            refresh_button.click(
                show_progress, inputs=progress_category, outputs=progress_outputs
            )
            progress_category.change(
                show_progress, inputs=progress_category, outputs=progress_outputs
            )

        app.load(show_progress, inputs=progress_category, outputs=progress_outputs)
    return app


def build_oidc_server(blocks: gr.Blocks, config: OidcConfig) -> "FastAPI":
    """Wrap the Gradio app in routes that sign in through Okta (OIDC, Authorization Code + PKCE)."""
    from authlib.integrations.starlette_client import (  # load only when OIDC is used
        OAuth,
        OAuthError,
    )
    from fastapi import FastAPI, Request
    from starlette.middleware.sessions import SessionMiddleware
    from starlette.responses import HTMLResponse, RedirectResponse

    server = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def current_user(request: Request) -> str | None:
        return session_identity(request.session.get("user"), config.allowed_subject)

    @server.middleware("http")
    async def send_signed_out_visitors_to_login(request: Request, call_next):
        # Page loads only: Gradio's own API calls should still get a plain 401.
        if request.url.path in ("/app", "/app/") and current_user(request) is None:
            return RedirectResponse("/login")
        return await call_next(request)

    # Added last so it runs first: the session must be loaded before the check above reads it.
    server.add_middleware(
        SessionMiddleware,
        secret_key=config.session_secret,
        max_age=SESSION_MAX_AGE_S,
        same_site="lax",
        https_only=True,
    )

    oauth = OAuth()
    oauth.register(
        "okta",
        client_id=config.client_id,
        client_secret=config.client_secret,
        server_metadata_url=config.metadata_url,
        client_kwargs={
            "scope": "openid profile email",
            "code_challenge_method": "S256",
        },
    )

    @server.get("/")
    def home(request: Request):
        return RedirectResponse("/app/" if current_user(request) else "/login")

    @server.get("/login")
    async def login(request: Request):
        request.session.clear()  # every sign-in starts from a clean session
        return await oauth.okta.authorize_redirect(
            request,
            config.redirect_uri,
            acr_values=REQUIRED_ACR,
            prompt=FORCE_REAUTH,  # both factors every time, even with an Okta session
        )

    def refuse(request: Request, reason: str):
        print(f"(Sign-in refused: {reason})")
        request.session.clear()
        return HTMLResponse(
            "Sign-in failed. <a href='/login'>Try again</a>.", status_code=403
        )

    @server.get("/auth")
    async def auth(request: Request):
        try:
            token = await oauth.okta.authorize_access_token(request)
        except OAuthError as error:
            return refuse(request, f"Okta sign-in error: {error}")
        claims = token.get("userinfo")
        if not claims:
            return refuse(request, "Okta's response contained no ID token")
        try:
            user = check_identity(claims, config.allowed_subject, REQUIRED_ACR)
        except LoginRejected as error:
            return refuse(
                request,
                f"{error} (sub={claims.get('sub')}, amr={claims.get('amr')}, acr={claims.get('acr')})",
            )
        print(
            f"(Signed in: {user['email'] or user['sub']}; amr={claims.get('amr')}, acr={claims.get('acr')})"
        )
        request.session.clear()  # drop the sign-in state; keep only who you are
        request.session["user"] = user
        return RedirectResponse("/app/")

    @server.get("/logout/")
    def logout(request: Request):
        request.session.clear()
        return HTMLResponse("Signed out. <a href='/login'>Sign in again</a>.")

    return gr.mount_gradio_app(
        server, blocks, path="/app", auth_dependency=current_user
    )


def main() -> None:
    args = parse_args()
    load_dotenv(
        # .env is the single source of truth, not whatever the terminal inherited
        override=True
    )
    try:
        oidc = load_oidc_config(os.environ)
    except ValueError as error:
        raise SystemExit(f"Login misconfigured: {error}") from None
    username = os.environ.get("SPEECH_COACH_USER")
    password_hash = os.environ.get("SPEECH_COACH_PASSWORD_HASH")
    if not oidc and not (username and password_hash):
        raise SystemExit(
            "No login configured: set up Okta (OIDC) or a password in .env"
        )

    print("Loading speech model...")
    transcriber = Transcriber()
    coaches = load_coaches(args)
    default = CLAUDE if args.coach == "api" and CLAUDE in coaches else LOCAL
    threading.Thread(target=coaches[LOCAL].warm_up, daemon=True).start()

    if oidc:
        blocks = build_app(transcriber, coaches, default, logout_url="/logout/")
        print(
            f"Sign-in: Okta. Open {oidc.public_url} (with 'tailscale serve 7860' running)"
        )
        uvicorn.run(build_oidc_server(blocks, oidc), host="127.0.0.1", port=7860)
    else:
        blocks = build_app(transcriber, coaches, default)
        print("Sign-in: password. (Okta not configured)")
        blocks.launch(
            server_name="127.0.0.1",
            auth=make_checker(username, password_hash),
            inbrowser=True,
        )


if __name__ == "__main__":
    main()
