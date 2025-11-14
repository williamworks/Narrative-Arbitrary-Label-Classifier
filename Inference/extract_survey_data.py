# extract_survey_data.py
import os
import pandas as pd
from sqlalchemy import create_engine, text
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
# ---------- CONFIG ---------- #
# You can replace this with environment variables for security
DB_TYPE = os.getenv("DB_Type")
DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_USER")
DB_HOST = os.getenv("DB_USER")
DB_NAME = os.getenv("DB_USER")
DB_DRIVER = os.getenv("DB_USER") # or "PostgreSQL", etc.

##############
print("\nInput Survey Year: ")
year = input()
##############

# Output folder
OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- CONNECTION STRING ---------- #
CONN_STR = f"{DB_TYPE}://{DB_USER}:{DB_PASS}@{DB_HOST}/{DB_NAME}?driver={DB_DRIVER}"

# ---------- QUERY ---------- #
QUERY = """
DECLARE @Year VARCHAR(8) = :year

select
SurveyID,
RespondentID,
SurveyID + '_' + RespondentID as 'SurveyRespondentID',
Permanency,
DateTime,
Dept,
Role,
QuestionID,
case
    when Response in ('','test') then null
	else lower(Response)
end as 'Response'
from [DataWarehouse].[SurveyResponses]
where QuestionID in (
	'Comment',
	'More-Communication',
	'More-DiversityAndInclusiveness',
	'More-Grades',
	'More-LeadershipAndStratDirect',
	'More-MyJob',
	'More-OppGrowth',
	'More-QualityOfSupervision',
	'More-RewardsAndRec',
	'More-Team',
	'More-WorkEnvironment'
	)
and Response not in ('','1','2','3','4','5','6','7','8','9','10','A','B','C','D','F','Did not respond','Test','None','None ','N/A','NA','na','No additional information. ')
and SurveyID = @Year
"""

# ---------- MAIN ---------- #
def export_survey_data():
    # Create engine
    engine = create_engine(CONN_STR)

    print("[INFO] Connecting to database...")
    with engine.connect() as conn:
        print("[INFO] Running query...")
        df = pd.read_sql(text(QUERY), conn, params={"year": year})

    # Create timestamped filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"employee_survey_{year}.csv"
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Export CSV
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"[SUCCESS] Exported {len(df)} rows to {filepath}")

    return filepath


if __name__ == "__main__":
    export_survey_data()