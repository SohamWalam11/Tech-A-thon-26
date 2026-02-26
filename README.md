# Digital Twin Safety Platform (Core Backend + Trust Layer)

## 1) Smart Contract Deployment

1. Configure env:
   - Copy `contracts/.env.example` to `contracts/.env`
   - Fill RPC and wallet values
2. Install and compile:
   - `cd contracts`
   - `npm install`
   - `npm run build`
3. Deploy to Amoy:
   - `npm run deploy:amoy`
4. Result:
   - Contract artifact ABI: `contracts/artifacts/contracts/SafetyTrust.sol/SafetyTrust.json`
   - Deployed address printed in terminal

## 2) Backend Configuration

1. Configure env:
   - Copy `backend/.env.example` to `backend/.env`
   - Fill Supabase + Polygon + signer values
   - Set `SAFETY_CONTRACT_ADDRESS` from deploy output
2. Install backend deps:
   - `cd backend`
   - `python -m venv .venv`
   - `.\.venv\Scripts\activate`
   - `pip install -r requirements.txt`
3. Start API:
   - `uvicorn main:app --host 0.0.0.0 --port 8000 --reload`

## 3) FastAPI Endpoint

- `POST /process_frame`
  - Form fields:
    - `camera_id` (string)
    - `image` (jpeg/png/webp)

If violations are detected:
1. Evidence image uploads to Supabase Storage
2. Violation JSON inserts to `safety_logs`
3. SHA-256 payload hash is anchored on-chain via background task

## Security Notes

- Never commit `.env` files.
- Use dedicated signer wallet with minimum required contract role (`LOGGER_ROLE`).
- Rotate service keys and private keys regularly.
