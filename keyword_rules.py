"""C1 keyword classifier: three nested tiers of human-task patterns (shared by 20_ and 30_ scripts).

T1 tagged       – the plan explicitly assigns the task to a person ([user], Manual:, (manual), 【人工】 …)
T2 manual-check – T1 + explicit manual verification (manually test/verify, manual QA, in a real browser/device …)
T3 broad        – T2 + deploy to a real environment, monitor production, approval / sign-off, stakeholders
"""
import re

T1 = re.compile(
    r"\[\s*(user|human|manual|operator|maintainer|owner\s*:\s*(user|human|me|maintainer|operator))\s*\]"
    r"|^\W*(\d+(\.\d+)*\.?\s*)?(\*\*)?(manual|human|operator|user)(\*\*)?\s*[:：]"
    r"|\((manual|user|human|operator)( (step|task|action|only))?\)\s*\W*$"
    r"|【(人工|手动|手動|用户|用戶)】", re.I)
T2 = re.compile(
    r"\bmanually\b.{0,25}\b(test|verify|check|confirm|validate|inspect|review|run|try|exercise|walk)"
    r"|\b(test|verify|check|confirm|validate|inspect|review)\w*\b.{0,15}\bmanually\b"
    r"|\bmanual (qa|smoke|test|testing|verification|check|walkthrough|e2e|inspection)\b"
    r"|\b(test|verify|check)\w*\b.{0,30}\bin (a |the )?(real |actual )?(browser|device|simulator|emulator)\b"
    r"|\bon (a )?(real|physical) device\b|\bby hand\b"
    r"|手动测试|手動測試|人工测试|人工測試|手动验证|手動驗證|人工验证|人工驗證|手動で|probar manualmente|testar manualmente",
    re.I)
T3 = re.compile(
    r"\bdeploy\w*\b.{0,30}\b(prod|production|staging|server|vercel|netlify|fly\.io|heroku|cloud run|cluster)\b"
    r"|\bmonitor\w*\b.{0,30}\b(prod|production|logs|metrics|dashboard|after deploy)"
    r"|\b(get|obtain|request|seek)\b.{0,20}\b(sign-?off|approval)\b|\bstakeholders?\b|\buser acceptance\b|\buat\b"
    r"|部署到|上线|上線",
    re.I)
# phrases that look human but are code (enum values, UI labels, feature names)
NOT_HUMAN = re.compile(r"\bmanual (input|mode|entry|override|trigger|refresh|sync|selection|event|download)\b"
                       r"|\b(enum|const|flag|option|button|toggle|field)\b.{0,30}\bmanual\b", re.I)


def add_tiers(df, col="text"):
    """Add boolean columns T1 ⊂ T2 ⊂ T3 to df (in place) and return it."""
    clean = ~df[col].str.contains(NOT_HUMAN)
    df["T1"] = clean & df[col].str.contains(T1)
    df["T2"] = df.T1 | (clean & df[col].str.contains(T2))
    df["T3"] = df.T2 | (clean & df[col].str.contains(T3))
    return df
