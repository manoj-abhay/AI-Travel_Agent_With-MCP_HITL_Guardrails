# Deploying AI Travel Agent to Google Cloud Run

Windows + Git Bash. Takes about 30 minutes the first time.
After that, every update is **one command** (step 7).

```
Your PC ──(gcloud run deploy --source .)──► Cloud Build (builds the Dockerfile)
                                                │
                                                ▼
Visitors ──► https://ai-travel-agent-xxxx.europe-west1.run.app  (Cloud Run)
                                                │
                                   Groq · Tavily · OpenWeather · Render Postgres
```

**Region:** `europe-west1` (Belgium). It is a Tier 1 region (cheapest pricing,
so the free tier lasts longest) and close to Germany.

---

## 1. Create a Google Cloud account

1. Go to <https://console.cloud.google.com> and sign in with your Google account.
2. Accept the terms and **add a billing account** (credit or debit card).
   This app stays inside the free tier, but Cloud Run needs billing turned on.
3. **Set a budget alert right away** so a mistake can never surprise you:
   Console → **Billing** → **Budgets & alerts** → **Create budget** →
   amount **5 €** → alerts at 50 %, 90 %, 100 % → Save.
   (A budget sends emails; it does not stop the app. The usage limits in the
   app and `--max-instances 1` are what keep costs near zero.)

## 2. Install the Google Cloud CLI

1. Download and run the Windows installer:
   <https://cloud.google.com/sdk/docs/install>
2. Close and reopen Git Bash, then check:
   ```bash
   gcloud --version
   ```
   If Git Bash says `gcloud: command not found`, use the **Google Cloud SDK
   Shell** that the installer added to the Start menu for the commands below.

## 3. Create the project

Pick a project ID: lowercase, globally unique, e.g. `ai-travel-agent-maxxx`.
Replace `YOUR_PROJECT_ID` with it everywhere below.

```bash
gcloud auth login
gcloud projects create YOUR_PROJECT_ID --name="AI Travel Agent"
gcloud config set project YOUR_PROJECT_ID
gcloud config set run/region europe-west1
```

Link billing to the project:
Console → **Billing** → **Account management** → **My projects** →
next to `YOUR_PROJECT_ID` click **⋮ → Change billing** → choose your account.

## 4. Turn on the services and give the build permission

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

New projects build with the "Compute Engine default service account", which
needs the **Cloud Run Builder** role. Without it the first deploy fails with
a `PERMISSION_DENIED` error.

```bash
PROJECT_NUMBER=$(gcloud projects describe YOUR_PROJECT_ID --format="value(projectNumber)")
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role="roles/run.builder"
```

Wait **2–3 minutes** before deploying: the permission takes a moment to apply.

## 5. Put your settings in `env.yaml`

In the project folder:

```bash
cp env.yaml.example env.yaml
code env.yaml        # or: notepad env.yaml
```

Fill in the same keys as your `.env`, in YAML style (`KEY: "value"`).
For `DATABASE_URL` use Render's **External** Database URL.

`env.yaml` contains your secrets. It is listed in `.gitignore`,
`.dockerignore` and `.gcloudignore`, so it is never committed, never put in
the image and never uploaded with the source code. It is only read by the
deploy command.

## 6. Deploy

Run this **inside the project folder** (where `Dockerfile` is):

```bash
gcloud run deploy ai-travel-agent \
  --source . \
  --region europe-west1 \
  --allow-unauthenticated \
  --env-vars-file env.yaml \
  --memory 1Gi \
  --cpu 1 \
  --timeout 300 \
  --concurrency 10 \
  --min-instances 0 \
  --max-instances 1
```

- The first time it asks to create an Artifact Registry repository named
  `cloud-run-source-deploy`: answer **Y**.
- The build takes about **3–6 minutes**. At the end you get:
  `Service URL: https://ai-travel-agent-xxxxxxxx.europe-west1.run.app`

What the options do:

| Option | Why |
|---|---|
| `--source .` | Uploads the folder; Cloud Build builds the `Dockerfile` |
| `--allow-unauthenticated` | Anyone with the link can open the site |
| `--memory 1Gi --cpu 1` | Room for the app plus the two MCP server processes |
| `--timeout 300` | A plan can take up to ~1 minute; 5 minutes is a safe ceiling |
| `--min-instances 0` | Turns off when nobody uses it, so it costs nothing when idle |
| `--max-instances 1` | Keeps costs capped, and the usage limits rely on a single instance |

## 7. Use it and update it

- **Open** the Service URL. After a quiet period the first page load takes
  about 10–20 seconds (the app is starting); after that it is fast.
- **Check** `https://…run.app/health`, which should say `"status":"ok"`.
- **Logs:** Console → **Cloud Run** → `ai-travel-agent` → **Logs**.
  If the page shows "Error ID: abc12345", search the logs for `abc12345`.
- **Deploy new code:** run the step 6 command again.
- **Change one setting** without rebuilding, e.g. when moving to Neon:
  ```bash
  gcloud run services update ai-travel-agent --region europe-west1 \
    --update-env-vars DATABASE_URL="postgresql://...neon.tech/...?sslmode=require"
  ```
  Also update `env.yaml`, so the next full deploy keeps the new value.

## 8. Costs

| Service | Free every month | This app |
|---|---|---|
| Cloud Run | 180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests | A plan uses roughly 30–90 vCPU-seconds: thousands of plans fit |
| Cloud Build | 2,500 build-minutes | About 5 minutes per deploy |
| Artifact Registry | 0.5 GB of stored images | Each deploy stores a new image. Delete old ones now and then: Console → **Artifact Registry** → `cloud-run-source-deploy` |

The real limit is the free **Groq** quota (about 15 full plans a day), which
is why the app has `RATE_LIMIT_PER_IP_PER_HOUR` and `RATE_LIMIT_PER_DAY`.

## 9. If something goes wrong

| You see | Fix |
|---|---|
| `PERMISSION_DENIED` during the build | Do step 4, wait 3 minutes, deploy again |
| "Billing account … not found / disabled" | Link billing to the project (step 3) |
| "The user-provided container failed to start and listen on the port" | Open the logs. Usually a missing or wrong value in `env.yaml` (most often `DATABASE_URL` or `GROQ_API_KEY`) |
| Page says "The AI model can't be used right now" | Check `GROQ_API_KEY` and `GROQ_MODEL` in `env.yaml`, then deploy again |
| Page says "…limit of 10 requests per hour" | The usage limit works. Raise it in `env.yaml` if needed |
| Render database expired | Create a Neon database and change `DATABASE_URL` (step 7) |

## Optional: test the container on your PC first

With Docker Desktop installed:

```bash
docker build -t ai-travel-agent .
docker run --rm -p 8080:8080 --env-file .env ai-travel-agent
```

Then open <http://localhost:8080>. (`--env-file` reads `.env` as is: values
must not be wrapped in quotes there.)
