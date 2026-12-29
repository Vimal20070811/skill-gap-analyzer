from analyzer import RES, ROLES, analyze


def test_every_role_skill_has_a_resource():
    assert {s for r in ROLES.values() for s in r} <= set(RES.skill)


def test_no_skills_means_zero_match():
    r = analyze({}, "Data Analyst")
    assert r["match"] == 0 and len(r["gaps"]) == len(ROLES["Data Analyst"])


def test_full_skills_means_no_gaps():
    r = analyze(ROLES["Java Developer"], "Java Developer")
    assert r["match"] == 100 and r["gaps"] == []


def test_aliases():
    r = analyze({"JS": 5}, "Frontend Developer")
    assert "javascript" not in [g["skill"] for g in r["gaps"]]
