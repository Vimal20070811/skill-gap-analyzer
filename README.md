# Student Skill Gap Analyzer

Compares a student's skills with a target role and recommends what to learn next.

## Run
    pip install -r requirements.txt
    uvicorn app:app --reload
Open http://127.0.0.1:8000. Run tests with `python -m pytest`.

## Environment variables
Copy `.env.example` to `.env` for local configuration. The `.env` file is ignored by Git.

    copy .env.example .env

## How it works
1. Gap = required level minus current level, for each skill in the role.
2. Match % = covered levels / required levels.
3. TF-IDF + cosine similarity measures how close each missing skill is to what you know.
4. Priority = gap x required level x (1 + similarity).
5. Cosine similarity on skill vectors finds the closest roles.

## Limits
Role requirements, resources and hours are hand-written sample data. There is no
trained predictive model, so there is no accuracy figure to report.
