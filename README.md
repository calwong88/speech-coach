# Speech Coach

A privacy-first speaking practice app. Answer a question out loud, and Speech Coach measures **how** you said it (filler words, pauses, pace, repetitions, length), gives it a delivery score from 0 to 100, then an AI coach gives feedback on **what** you said: your main point, your structure, and how you ended.

By default, all speech processing runs on your own computer and your voice never leaves your own devices. An optional cloud coach (Claude) is available when you ask for it, and only redacted text is sent.

## Why I built this

Being an introvert, I wanted a private way to practise speaking (interview answers, explaining technical ideas, everyday conversation) and get honest, measurable feedback instead of guessing how I sounded. Eventually, I want to communicate naturally and effectively. Building it myself was also a way to learn Python, local AI models and test-driven design. My end goal is a fully interactive avatar I can have conversations with, one that evaluates how I communicate so I can keep improving the way I speak.

## Identity and access highlights

- **Single sign-on with Okta** (OIDC, Authorization Code + PKCE), configured in my own developer tenant
- **Phishing-resistant MFA**, requested by the app (`acr_values`) and verified in the ID token (`amr`/`acr`), including passwordless passkey sign-in
- **Authentication separate from authorization:** Okta proves who you are; the app decides who's allowed, by permanent user ID
- **Revocation takes effect immediately:** the allowlist is checked on every request, not only at sign-in
- **Defence in depth:** private network (Tailscale), assignment in Okta, a default-deny sign-in policy, and the app's own checks
- **Every access decision is tested,** including the refusals

## What a practice session looks like

```text
Enter = 'Tell me about yourself.' | r = random | r <category> (behavioural, conversation, explain, opener, project) | or type your own question
> r explain

Question (explain): What is an access review, and why do companies do them?
Target length: 45–60 s

=== Transcript ===
An access review is [uh] a regular check where managers confirm who still needs access (pause 1.2s)
to each system {system} and that keeps access limited to what people need for their job ...
Key: [uh] filler   {system} repeated word   (pause 2.4s) pause of 1 s or more

=== Scorecard ===
Delivery score:   88/100 (fillers 65, long pauses 100, pausing 88, length 100)
Duration:         52.0 s (within the 45–60 s target)
Pace:             80 words/min (69 words)
Time pausing:     17.4 s of 52.0 s (33%)
Speaking rate:    120 words/min (pauses removed)
Fillers:          3 (3.5/min) {'uh': 3}
Possible fillers: {'basically': 2}
Repetitions:      system
Pauses >= 0.5 s:  17 (long >= 2 s: 0)

=== Coach ===
Main point:   An access review checks who has access and removes what isn't needed, for compliance and lower risk.
What worked:  "a regular check where managers confirm who still needs access"
              It defines the term in your first sentence and says who does it.
Fix next:     Give the reasons clearly instead of trailing off after the first one.
You said:     "and that keeps access limited to what people need for their job"
Try:          "That keeps access limited to what each job needs, which lowers risk and satisfies auditors."
Ending:       trailed off. Close on one summary sentence, then stop.
Next attempt: Keep the opening as it is, then give two reasons and finish within 60 seconds.

Enter = same question again | n = new question | q = quit:
```

*(Example output.)* Answer the same question again and you get a before/after table:

```text
=== Compared with your last attempt ===
                    Before       Now
Fillers/min           9.3       3.5  better
Long pauses             1         0  better
Repetitions             0         1  worse
Duration             32 s      52 s
Speaking rate     132 wpm   120 wpm
```

The same practice loop runs in the browser (including from a phone), with a **Progress** tab that charts your delivery score, fillers, pauses and long pauses over time and compares your first sessions with your latest.

## How it works

```text
microphone ─► recorder ─► transcriber ─► cleanup ─► metrics ─► scorecard ─► AI coach ─► checks ─► feedback
 (terminal     (16 kHz)   (CrisperWhisper  (silence   (fillers,                (local by   (quotes,
  or browser)              on the GPU)      check,     pace,                    default;    length,
                  │                         loop       repetitions)             Claude      garbled)
                  │                         filter)        ▲                    opt-in)        │
                  └──► pause detector (audio loudness) ────┘                                    ▼
                                                                              history (data/history.jsonl)
```

| Module | Responsibility |
| --- | --- |
| `recorder.py` | Records from the terminal until you press Enter; trims the keypress click |
| `transcriber.py` | Runs CrisperWhisper 2 on the GPU with PyTorch; the only file that knows about the speech model |
| `words.py` | The `Word` type, token cleanup, silence check and repetition-loop filter |
| `pauses.py` | Pauses and the speech span, measured from audio loudness |
| `metrics.py` | Deterministic speech metrics |
| `score.py` | The delivery score: plain arithmetic on the metrics, with its thresholds in one place |
| `annotate.py` | Marks fillers, repeated words and pauses inside the transcript |
| `corrections.py` | Fixes known mishearings of my vocabulary in the displayed text |
| `pipeline.py` | Turns a recording into an analysis; shared by the CLI, the web app and experiments |
| `practice.py` | One attempt in three steps (analyze, coach, save); shared by the CLI and the web app |
| `coach.py` | Prompt, response schema, deterministic checks on the coach's output, retry, and the local (Ollama) coach |
| `api_coach.py` | The opt-in Claude API coach; reuses every check in `coach.py` |
| `redact.py` | Replaces name and employer with placeholders before any text is sent |
| `questions.py` + `questions.toml` | Question bank by category, with target lengths |
| `compare.py` | Before/after comparison of two attempts |
| `history.py` | One JSON line per session, versioned |
| `dedupe.py` | Finds sessions saved twice from the same recording; writes a cleaned copy of the history |
| `remeasure.py` | Measures every saved recording again with the current speech model; writes a new copy of the history |
| `progress.py` | Progress over time from every history version; leaves out records that break the pause invariant |
| `report.py` | Turns results into display text for both interfaces |
| `auth.py` | Salted scrypt password hashing and constant-time login checks |
| `oidc.py` | Okta (OIDC) settings and the identity check after sign-in: allowed user and MFA; no network, so it's fully unit-tested |
| `cli.py` | The terminal practice loop; connects the modules and displays results, with no logic of its own |
| `web.py` | The browser app: Practice and Progress tabs, behind an Okta sign-in or a password |
| `habits.py` | Practice days, streak, the daily reminder rules and topic validation; pure and fully tested |
| `remind.py` | Sends the daily reminder through ntfy, unless you've already practised today |

## Design decisions

<!-- markdownlint-disable MD029 -- decisions are numbered continuously across sections -->

Each decision below was tested, not assumed. The experiments behind them are in [`experiments/`](experiments/).

### Measuring speech

1. **CrisperWhisper instead of standard Whisper.** Standard Whisper is trained to write what you *meant*, so it silently drops "um", "uh" and stutters, which are exactly what this app measures. The well-known prompt trick didn't bring them back; CrisperWhisper, a verbatim fine-tune of Whisper, kept them. ([`filler_test.py`](experiments/filler_test.py))
2. **CrisperWhisper 2, because the first version wasn't repeatable.** Transcribing one recording five times gave filler counts of 6, 1, 7, 1 and 7 ([`repeat_test.py`](experiments/repeat_test.py)). The model was getting stuck repeating a word, then retrying at random ([`segment_debug.py`](experiments/segment_debug.py)). Turning the retries off made the results identical, but identically wrong: it kept the loop and lost the start of the answer. CrisperWhisper 2 counted 10 fillers, matching my own count by ear, and gave the same transcript every time ([`crisper2_test.py`](experiments/crisper2_test.py)). Every saved recording was then measured again, so the whole history uses one model. Consistent isn't the same as correct: only listening to the recording settled it.
3. **No AI in the scoring.** Metrics are plain, deterministic Python. The same transcript always gives the same numbers, so progress can be tracked and every rule is unit-tested.
4. **A delivery score that explains itself.** The score averages up to four parts: fillers per minute, long pauses per minute, time spent pausing, and length against the question's target. Every part is always shown, because a single number doesn't say what to fix. The thresholds were checked against my own sessions ([`score_check.py`](experiments/score_check.py)): the first version gave about half of them 0 for fillers, so it couldn't show improvement. The score is worked out from the saved measurements and never stored, so changing a threshold updates every past session too.
5. **Certain vs. possible fillers.** "Um" is always a filler; "like" and "basically" often aren't. Only certain fillers count toward the score.
6. **Time comes from the audio, not the word timestamps.** Word timestamps from the original speech model ran back to back, with silence absorbed into the words. Pauses and the answer's duration are both measured from loudness in 30 ms frames, with a threshold relative to each recording's own speaking level. Using one source for both guarantees that pause time can never exceed the duration, and a test checks that invariant.
7. **Two defences against hallucinated words, cross-checked against the audio.**
   - *Invented words at the end:* any word that starts without at least 0.1 s of sound after it is dropped.
   - *Repetition loops:* CrisperWhisper 2 detects loops while it transcribes, and a filter drops any 1–3 word pattern repeated 5+ times as a safety net.

   Every removed word is printed, so nothing disappears silently.
8. **Vocabulary fixes apply to the display only.** Giving the model a vocabulary hint backfired: `hotwords` dropped two-thirds of a recording, and `initial_prompt` cost 20% of detected fillers ([`vocab_test.py`](experiments/vocab_test.py), run on the original model). A lookup table corrects known mishearings ("Bemo" → "BMO", "a m l" → "AML") in the text you read, while metrics use the original words.

### The AI coach: it advises, the code decides

9. **The coach interprets; it never measures.** It receives the transcript and the scorecard numbers and judges what software can't: the main point, structure, clarity and the ending. It is told never to count or calculate anything itself.
10. **Every claim the coach makes about your words is checked.** The response is forced into a JSON schema (pydantic, enforced by Ollama or the Claude API), then verified in code: quotes must really appear in the transcript, must be under 30 words, must not quote garbled recognition, and the praised sentence can't also be the one it rewrites. If a check fails, the coach gets one retry with the specific problems; anything still unverified is hidden, never shown.
11. **The coach only runs when there's something to coach.** Below 15 words, the app skips the coach instead of letting it invent advice for an answer that wasn't given. If the coach fails for any reason (empty response, invalid JSON, Ollama not running), the error is reported and the session is still scored and saved.
12. **Your transcript is data, not instructions.** It's wrapped in tags, and angle brackets are stripped so it can't close its own tag and pose as instructions. A test writes out that attack and proves it fails.
13. **The schema shapes the reasoning.** The model fills fields in order, so `main_point` comes first: it states what you said before it judges it. `ended_clearly` is a boolean so the history can track it over time.
14. **The model is chosen by measurement, not by release date.** With thinking on, qwen3.5:9b used over 4,000 tokens on a technical answer and ran out of room; qwen3:14b finished in 416 tokens and 18.6 s on the same recording ([`think_debug.py`](experiments/think_debug.py)).
15. **The coach models were chosen by blind comparison.** Five saved sessions were reviewed by qwen3:14b, qwen3.5:9b and Claude Sonnet and rated 1–5 without knowing which model wrote which ([`coach_compare.py`](experiments/coach_compare.py)). Across two runs (prompt v3, then v4), Claude Sonnet rated highest (4.4, then 4.6), was never beaten by a local model on any answer, and had no fields left unverified after retries. Of the local models, qwen3.5:9b rated above qwen3:14b both times (3.6 vs 3.4, then 3.6 vs 2.8), so it is the default local coach; qwen3:14b handles `--think`, where qwen3.5:9b's reasoning overruns its token limit. A rushed first rating ranked the models differently and was discarded.

### Data and privacy

16. **Local by default, cloud only when asked.** Recordings and history live in `data/`, which is excluded from Git. The Claude coach runs only when chosen: with `--coach api` in the terminal, or per answer in the browser, where the selected coach is always visible and the feedback says which one wrote it. If no API key is configured, or the SDK can't load, the Claude option isn't offered (fail closed).
17. **Personal details are redacted before anything leaves the machine, and a test proves it.** Name and employer are replaced with placeholders, after vocabulary corrections have fixed known mishearings. A spy coach records everything that would be sent to the API and asserts that neither appears, including in retries. The API key lives in a git-ignored `.env`, with one key per device so each can be revoked separately.
18. **Versioned history.** Each session is one line of JSON in `data/history.jsonl`, with a `schema_version`, the speech model and the coach's `prompt_version`, so sessions recorded under different rules can always be told apart.
19. **One recording counts once.** Asking for feedback twice on the same answer used to save it twice, which skewed the averages and compared an answer with itself. Recordings are now recognised by a SHA-256 fingerprint of their contents: a repeat still gets feedback, but isn't saved. The tools that clean or re-measure the history write a new file and never change the original.

### Access control

20. **Phone access without exposing the app.** The app listens only on this computer (`127.0.0.1`). Tailscale Serve forwards to it over HTTPS within a private network of my own devices (browsers only allow the microphone on secure pages), so nothing is reachable from the internet or the local Wi-Fi. It uses `tailscale serve`, never `funnel`, which would publish it to the internet.
21. **A real login, not just a password check.** One user; the password is stored only as a salted scrypt hash in `.env` and compared in constant time; username and password are always both checked; and the app refuses to start without a login configured (fail closed). Together with Tailscale, that's two independent layers of access control.
22. **Single sign-on, with identity and MFA checked by the app as well as by Okta.** When Okta is configured, the browser app signs in with OpenID Connect (Authorization Code flow with PKCE) and the password login is not used. Authlib verifies the ID token (signature, issuer, audience, expiry, nonce); the app then decides who may use it. It matches on `sub`, Okta's permanent user ID, rather than email, which can change or be unverified. It asks Okta for two-factor assurance on every sign-in (`acr_values=urn:okta:loa:2fa:any`) and verifies it in the token: `mfa` in `amr` (separate factors, such as password plus passkey), or the requested two-factor `acr` (one authenticator that is multi-factor by itself, such as a passkey unlocked by a fingerprint, which Okta reports as only `pop` in `amr`). A possession factor alone is refused. Testing on a real phone found this case: checking `amr` for `mfa` alone wrongly refused passwordless biometric sign-in.
23. **Authorization is re-checked on every request, so revoking access is immediate.** While testing, removing my user from the allowlist didn't end my open session: the check only ran at sign-in, and the session cookie stayed valid for 8 hours. Now every request compares the session's `sub` with the allowlist, so a revoked user is refused on their next click. It's the same reason offboarding ends active sessions, not just access.
24. **Two sessions, kept deliberately separate.** The app's session is a signed, HTTPS-only, `SameSite=Lax` cookie that holds only `sub`, email and name (no tokens), lasts 8 hours, and is started fresh at sign-in to prevent session fixation. Okta's session is separate. Signing out ends the app session; because every sign-in sends `prompt=login`, Okta asks for factors again even when its own session is still active.
25. **The Okta tenant is configured for least privilege and default deny.** Authorization Code grant only (no implicit flow, no refresh tokens), exact HTTPS redirect URIs (no wildcards, no `localhost` placeholders), access by explicit assignment with self-service requests disabled, and an app sign-in policy requiring two factor types with phishing resistance and user interaction, re-checked hourly, ending in a catch-all rule that denies everything else.
26. **Login configuration fails closed.** A partly configured Okta setup stops the app instead of falling back to the password login; issuer and public URL must be HTTPS; the session key must be long enough. Settings come only from `.env` (`override=True`): during testing, the terminal already held a stale, corrupted copy of a setting, which would otherwise have taken precedence, and the startup check caught it. The browser only ever sees "Sign-in failed"; the reason, with `sub`, `amr` and `acr` but never a token, goes to the terminal.

### Habits

27. **A reminder only when it's needed.** A scheduled task runs daily at 7 pm and checks the history first: if you've already practised today, nothing is sent. Missed runs (the PC was asleep) catch up when it wakes, but not after 10 pm. The streak counts consecutive days with a real answer, and only breaks once a whole day passes without one.
28. **The notification channel is treated as untrusted.** ntfy has no accounts: the topic name works as the password, so it's a long random value kept in `.env`, and the app refuses short ones. The notification carries only today's question and the streak: no name, transcripts, scores or app address.
29. **Habit logic never reads the clock.** Every function takes "today" as an argument, so the streak and reminder rules are tested against fixed calendars, and tests don't change their answers from one day to the next.

<!-- markdownlint-enable MD029 -->

## Setup

**Tested on:** Windows 11, Python 3.12, NVIDIA RTX 5060 Ti (16 GB).

**1. Install [Ollama](https://ollama.com) and pull the coach models:**

```powershell
ollama pull qwen3.5:9b-q4_K_M   # default local coach
ollama pull qwen3:14b           # used with --think
```

**2. Set up the project:**

```powershell
git clone https://github.com/calwong88/speech-coach.git
cd speech-coach
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` includes the CUDA 12.8 build of PyTorch, which is a large download. The first run also downloads the CrisperWhisper 2 model (several GB) from Hugging Face.

**3. Optional: the Claude API coach.** Create an API key in the [Claude Console](https://platform.claude.com) (ideally one per device), set a monthly spending limit there, and put the key in a `.env` file in the project root:

```text
ANTHROPIC_API_KEY=your-key-here
```

Then confirm Git ignores it: `git check-ignore -v .env` should print the matching `.gitignore` rule.

**4. Optional: practise in the browser and from your phone.** The web app requires a login: a password (this step) or Okta single sign-on (step 5). To use a password, create one (it's typed hidden and never stored):

```powershell
python -c "from getpass import getpass; from speech_coach.auth import hash_password; print(hash_password(getpass('New password: ')))"
```

Add the result to `.env` as `SPEECH_COACH_PASSWORD_HASH=...`, along with `SPEECH_COACH_USER=yourname`. For phone access, install [Tailscale](https://tailscale.com) on the computer and your phone, run `python -m speech_coach.web`, and run `tailscale serve --bg 7860` once. It keeps running in the background, even after a reboot (`tailscale serve status` to check, `tailscale serve reset` to turn it off). Open the address it prints on your phone.

**5. Optional: sign in with Okta (OIDC) instead of a password.** In an Okta developer account, create an app integration: **OIDC**, **Web Application**, Authorization Code grant only (no refresh token), with PKCE required. Set its sign-in redirect URI to your Tailscale address followed by `/auth` (for example `https://your-pc.your-tailnet.ts.net/auth`), and assign it only to yourself. Attach an app sign-in policy that requires two factor types (this project also requires phishing resistance), ending in a catch-all rule that denies access. Then add all six settings to `.env`:

```text
OKTA_ISSUER=https://your-okta-domain
OKTA_CLIENT_ID=...
OKTA_CLIENT_SECRET=...
ALLOWED_SUBJECT=00u...
PUBLIC_URL=https://your-pc.your-tailnet.ts.net
SESSION_SECRET=...
```

- `ALLOWED_SUBJECT` is your Okta user ID (it starts with `00u`). It's shown in the Okta admin console on your user's page. A refused sign-in also prints it in the terminal.
- `SESSION_SECRET` signs the session cookie and must be at least 32 characters. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
- `OKTA_ISSUER` must be exactly the `issuer` value shown at `https://your-okta-domain/.well-known/openid-configuration` (Okta's org authorization server, which the app uses). Both it and `PUBLIC_URL` must start with `https://`.

Set all six or none: if only some are set, the app refuses to start. With Okta configured, start the web app as above, and open `PUBLIC_URL`. **Sign out** ends the app's session; the next sign-in asks for both factors again.

**6. Optional: a daily practice reminder on your phone.** Install the [ntfy](https://ntfy.sh) app and subscribe to a random topic:

```powershell
python -c "import secrets; print('speech-' + secrets.token_urlsafe(24))"
```

Add it to `.env` as `NTFY_TOPIC=...`. Preview the reminder with `python -m speech_coach.remind --dry-run` (nothing is sent), send a real test with `python -m speech_coach.remind --force`, then schedule it:

```powershell
schtasks /Create /TN "Speech Coach reminder" /TR "C:\path\to\speech-coach\remind.cmd" /SC DAILY /ST 19:00
```

In Task Scheduler, tick **Run task as soon as possible after a scheduled start is missed**. Each run is logged to `data\reminder.log`. On Android, set ntfy's battery usage to **Unrestricted** so notifications aren't delayed.

**Notes:**

- **GPU memory:** the speech model peaks at about 7 GB while transcribing. Check with `ollama ps` that the coach runs at `100% GPU`; with the default coach, both models fit on a 16 GB card. `--think` uses the much larger qwen3:14b, which probably no longer fits alongside it; if the coach spills onto the CPU, lower `NUM_CTX` in `coach.py` or use the default coach.
- **RTX 50-series (Blackwell):** these cards need a PyTorch build for CUDA 12.8 or later, which `requirements.txt` installs.
- **No audio recorded?** Check that the right microphone is the Windows default input, that desktop apps are allowed microphone access (Settings → Privacy & security → Microphone), and that no other app is holding the microphone. `python -m sounddevice` lists devices; the default input is marked `>`.
- **Windows Smart App Control** can block some compiled packages, such as a helper used by the Anthropic SDK. The local coach still works, and the API test skips itself where the SDK can't load.
- **Least privilege:** none of these commands need an administrator terminal.

## Usage

```powershell
python -m speech_coach.cli               # practise in the terminal with the local coach (thinking off)
python -m speech_coach.cli --think       # local coach with thinking: slower, sometimes more concrete
python -m speech_coach.cli --coach api   # Claude coach: best rated; name and employer redacted
python -m speech_coach.web               # practise in the browser, with Practice and Progress tabs
.\start.cmd                              # Windows: the same, in its own window (make a desktop shortcut for one-click start)
python -m speech_coach.remeasure         # measure saved recordings again, after changing the speech model
python -m pytest                         # run the tests
```

The web app takes the same `--coach` and `--think` options as the terminal version.

At the terminal's question prompt: **Enter** for "Tell me about yourself", **`r`** for a random question, **`r explain`** (or `opener`, `behavioural`, `project`, `conversation`) for a random question from one category, or type your own. After each answer: **Enter** to try the same question again, **`n`** for a new question, **`q`** to quit. In the browser, pick a category and press **Random question**, or type your own, and choose the coach for each answer: **Local (private)** by default, or **Claude** for the strongest feedback (name and employer redacted).

To add questions, edit [`speech_coach/questions.toml`](speech_coach/questions.toml). A test validates the file, so a typo shows up in `pytest`, not mid-practice.

## Tests

The tests run in a few seconds, with no GPU, model or network needed. They include:

- **Regression fixtures from real recordings:** every odd token, invented ending and repetition loop found in practice became a test case.
- **An invariant:** total pause time can never exceed the answer's duration.
- **A security test:** a transcript trying to escape its tag.
- **A privacy test:** a spy coach proves that name and employer never reach the API.
- **A retry test:** a failing first answer proves the retry tells the model exactly what was wrong.
- **A data test:** the question bank file is validated like code.
- **Score tests:** each part is checked at its best, middle and worst values, long pauses are judged per minute, and microphone tests get no score.
- **History tests:** the same recording always gives the same fingerprint, a missing recording is never called a repeat, and re-measuring removes feedback that judged the old transcript.
- **A login test:** salted hashes differ for the same password, wrong users or passwords are rejected, and a malformed stored hash fails closed.
- **Single sign-on tests:** a partial or non-HTTPS Okta configuration is refused; the wrong user, a possession factor alone, a one-factor `acr`, and a missing or malformed `amr` are all refused; a passkey with the requested two-factor `acr` is accepted; and a session is refused as soon as its user is removed from the allowlist.
- **Habit tests:** practice days ignore microphone tests and count each day once; the streak survives until the day is over and breaks after a missed day; no reminder once you've practised; no late-night catch-up; and short or unsafe ntfy topics are refused.

The AI coach itself is evaluated with experiments in `experiments/`, not unit tests, because a language model's output isn't deterministic enough to assert on. Everything deterministic around it is unit-tested.

## Project structure

```text
speech-coach/
├── speech_coach/        # the application package (including questions.toml)
├── tests/               # unit tests: no GPU, model or network needed
├── experiments/         # the experiments behind each design decision
├── data/                # recordings, history and comparison results (git-ignored, never committed)
├── .env                 # secrets and settings (git-ignored, never committed)
├── remind.cmd           # run by Task Scheduler for the daily reminder
├── start.cmd            # one-click launcher for the browser app
├── requirements.txt
└── pyproject.toml       # Ruff and pytest configuration
```

## Known limitations

- **Filler counts are repeatable, but only lightly checked for accuracy.** The same recording now gives the same transcript in my tests, but I've compared the count with my own ears on one recording so far.
- **Some recordings are slow.** In my tests, answers of one to two minutes usually took about 6 to 12 seconds to transcribe, but one difficult recording took about 46.
- **Different microphones give slightly different numbers:** a phone records more room sound than a headset, which can shift pauses and fillers. Compare trends, not single sessions across devices.
- **Approximate positions:** word timestamps are approximate, so pause markers in the annotated transcript show roughly where a pause happened.
- **Vocabulary table:** corrections only fix mishearings that have already been seen and added.
- **Redaction** catches known spellings; a badly misheard name can slip through. Corrections run first to reduce this.
- **The coaches aren't perfect.** The local coach sometimes contradicts itself (praising and criticizing the same sentence) or adds wording you didn't say to a rewrite. The checks catch what can be checked; for the rest, only use a rewrite if it's true for you.
- **The local coach doesn't check technical accuracy.** It judges structure and clarity, so on "explain" questions it can praise an answer that gets a concept wrong (for example, describing single sign-on as one password for every site). Use `--coach api` for technical questions until this is addressed (see the roadmap).
- **Small comparisons:** the model comparison used five sessions per run. The ranking held across two runs, but it is a guide, not a benchmark, and it used transcripts from the original speech model.
- **`--think`** is slower, may not fit in GPU memory (see Setup), and on long reasoning it can still run out of room. When that happens, the session is still scored and saved.
- **Phone practice needs the computer on,** and the web app running, because all processing happens on its GPU.
- **Signing out ends the app session, not the Okta session.** The next sign-in still requires your factors again (`prompt=login`), but a full single logout through Okta's logout endpoint isn't implemented.
- **Okta sign-in needs internet access.** The password login exists only for machines where Okta isn't configured; the two are never active at the same time.
- **Single user by design.** The allowlist holds one Okta user ID. Supporting more people would mean a group-based check (for example, an Okta group claim) rather than a list of IDs.
- **Reminders need the PC on (or waking) that evening,** because the history lives there. If it stays off all day, no reminder is sent.
- **ntfy.sh is a third party.** It sees each notification's text (a practice question and a streak), and anyone who learned the topic name could read them. Keep the topic secret; replace it if it's ever exposed.
- **Platform:** tested only on Windows with an NVIDIA GPU.

## Roadmap

- [x] **Phase 1, core loop:** record, transcribe, measure, scorecard
- [x] **Phase 2, AI coach:** verified feedback with main point and ending, practice loop with attempt comparison, annotated transcript, question bank with target lengths, versioned history
- [x] **Coach model comparison:** local models vs. Claude on the same saved sessions, rated blind; opt-in Claude coach with redaction
- [ ] **More coach candidates:** test gpt-oss:20b as a local coach in the blind comparison (low reasoning effort; check it fits in GPU memory alongside the speech model), and add the OpenAI API as a second opt-in cloud coach, with redaction moved into a shared base class so every cloud coach redacts automatically
- [ ] **Technical accuracy for "explain" answers:** a prompt rule for the explain category asking the coach to flag technically inaccurate statements, tested in the blind comparison; until then, use `--coach api` for technical questions
- [x] **Phase 3, web app:** browser practice and progress charts, usable from a phone over Tailscale, behind a login
- [x] **Phase 3d, single sign-on:** OIDC login with an Okta developer tenant, with phishing-resistant MFA verified in the token and access re-checked on every request
- [x] **Phase 4, habit system:** a daily reminder on the phone, sent only on days you haven't practised, and a streak on the Progress tab
- [x] **Trustworthy measurements:** CrisperWhisper 2, repeat recordings removed, every saved session measured again, and a deterministic delivery score on the scorecard and Progress tab
- [ ] **Question-asking drills:** the app gives a statement (for example, "I just moved teams at work") and you record a follow-up question. Rule-based checks score it: open or closed, two questions at once, and whether you reused a word from what was said (a simple sign you were listening). An interview mode practises "Do you have any questions for us?", with feedback on whether your question is specific to the role or generic.
- [ ] **Listening and paraphrase drills:** the app plays a short clip with local text-to-speech (Piper or pyttsx3), you summarize it out loud, and your summary is compared with key points written in advance, so the scoring stays deterministic rather than relying on an AI's judgment. Fully local, reusing the record → transcribe → feedback pipeline.
- [ ] **Phase 5, conversation mode:** a spoken AI conversation partner with follow-up questions, working toward an interactive avatar
- [ ] **Phase 6, languages:** multilingual practice with per-language fillers and read-aloud drills

## Credits and licence

- [CrisperWhisper 2](https://huggingface.co/nyralabs/CrisperWhisper2.0_large) by Nyra Health: the speech model. **Its weights are licensed for research and other non-commercial use only** ([licence](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/main/LICENSE.md)), which also limits how this project as a whole can be used.
- [PyTorch](https://pytorch.org) and [Transformers](https://github.com/huggingface/transformers): speech model inference.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and the original [CrisperWhisper](https://github.com/nyrahealth/CrisperWhisper) (CC BY-NC 4.0): used by the earlier experiments.
- [Ollama](https://ollama.com) and [Qwen](https://github.com/QwenLM): the local coaches.
- [Claude](https://platform.claude.com/docs) by Anthropic: the optional cloud coach, via the official Python SDK.
- [Gradio](https://www.gradio.app): the browser interface.
- [Tailscale](https://tailscale.com): private HTTPS access from my own devices.
- [ntfy](https://ntfy.sh): push notifications for the daily reminder.
- [Okta](https://developer.okta.com): the identity provider for single sign-on and MFA, using a free developer tenant.
- [Authlib](https://authlib.org): the OpenID Connect client that verifies Okta's ID tokens.
- [pydantic](https://docs.pydantic.dev): validation of the coach's responses.
- This project's own code is released under the MIT Licence (see [`LICENSE`](LICENSE)).
