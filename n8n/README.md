# Trip approval by email with n8n

An n8n workflow around the TripPolicy API. An employee fills in a form, TripPolicy plans the trip and checks it against
the travel policy, and the manager decides from an email. The app itself is unchanged: n8n only uses its REST API.

![The workflow in the n8n editor](workflow.png)

1. **Form:** the employee enters the trip.
2. **TripPolicy API:** plans the trip and checks the policy (`POST /api/travel`).
3. **Email to the manager:** lists every violation with its policy clause. n8n then waits for the answer.
4. **Decision:** the manager approves or asks for changes (`POST /api/travel/approve`). If changes are requested, the
   app makes a new version and the manager gets a new email. After too many rounds the app closes the request.
5. **Result:** the employee gets an email, and the trip is saved in the n8n table `trip_log`.

Requests that the app blocks, for example prompt injection in a form field, never reach the manager.

## Run it

Needs Node 22.22 or newer (below 24) and the Python environment from the main README.

```bash
cd n8n && npm install && cd ..     # once, about 3 GB
./n8n/start.sh                     # offline test: no API keys, no cost
.venv/bin/python n8n/check_workflow.py   # optional: tests the whole workflow
```

| Page | Address |
|---|---|
| Trip form | http://localhost:5678/form/trip-request |
| Test inbox, all emails land here | http://localhost:1080 |
| n8n editor (create a local account on the first visit) | http://localhost:5678 |
| TripPolicy | http://localhost:8000 |

Stop it with Ctrl+C, or with `pkill -f n8n/start.sh` if it runs in the background.

**Offline test:** flights, hotels, weather and the AI texts are sample data. The API, the workflow graph, the approval
step, the computed policy checks and the audit trail are the real ones.
**`./n8n/start.sh --live`** uses the real AI and web search with the keys from `.env`.

## Limits

- Everything listens on 127.0.0.1. It is a local demo, not a public service.
- n8n logs in with the app's demo users, so every trip belongs to the same demo employee. A real setup needs its own
  service account and real user accounts.
- Whoever has the link in the manager's email can decide. A real setup should ask the manager to log in.
- The test inbox forgets its emails when it stops.
- n8n is fixed to 2.35.7, the last npm version for Node 22. n8n now recommends its Docker image for new setups.
