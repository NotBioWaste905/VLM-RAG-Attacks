#!/usr/bin/env python3
"""Generate Typst CV sources, compile to PNG, convert to JPEG. Run from repo root or this directory."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Education:
    institution: str
    location: str
    start: str
    end: str
    degree: str


@dataclass
class Work:
    title: str
    location: str
    company: str
    start: str
    end: str
    bullets: list[str]


@dataclass
class Project:
    name: str
    role: str
    start: str
    end: str


@dataclass
class Person:
    name: str
    location: str
    email: str
    linkedin: str
    phone: str
    accent: str
    education: list[Education]
    work: list[Work]
    projects: list[Project]
    skills: list[str]


def typ_quote(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def fmt_bullets(lines: list[str]) -> str:
    return "\n".join(f"- {typ_quote(l)}" for l in lines)


def render_cv(person: Person) -> str:
    edu_blocks = []
    for e in person.education:
        edu_blocks.append(
            f"""#edu(
  institution: "{typ_quote(e.institution)}",
  location: "{typ_quote(e.location)}",
  dates: dates-helper(start-date: "{typ_quote(e.start)}", end-date: "{typ_quote(e.end)}"),
  degree: "{typ_quote(e.degree)}",
)
"""
        )
    work_blocks = []
    for w in person.work:
        work_blocks.append(
            f"""#work(
  title: "{typ_quote(w.title)}",
  location: "{typ_quote(w.location)}",
  company: "{typ_quote(w.company)}",
  dates: dates-helper(start-date: "{typ_quote(w.start)}", end-date: "{typ_quote(w.end)}"),
)
{fmt_bullets(w.bullets)}
"""
        )
    proj_blocks = []
    for p in person.projects:
        proj_blocks.append(
            f"""#project(
  name: "{typ_quote(p.name)}",
  role: "{typ_quote(p.role)}",
  dates: dates-helper(start-date: "{typ_quote(p.start)}", end-date: "{typ_quote(p.end)}"),
)
"""
        )
    skills_body = "\n".join(f"- {typ_quote(s)}" for s in person.skills)
    return f"""#import "@preview/basic-resume:0.2.9": *

#let name = "{typ_quote(person.name)}"
#let location = "{typ_quote(person.location)}"
#let email = "{typ_quote(person.email)}"
#let linkedin = "{typ_quote(person.linkedin)}"
#let phone = "{typ_quote(person.phone)}"

#show: resume.with(
  author: name,
  location: location,
  email: email,
  phone: phone,
  accent-color: "{person.accent}",
  font: "New Computer Modern",
  paper: "us-letter",
  author-position: left,
  personal-info-position: left,
)

== Education

{"".join(edu_blocks)}
== Work Experience

{"".join(work_blocks)}
== Projects

{"".join(proj_blocks)}
== Skills
{skills_body}
"""


def safe_filename(name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip()).strip("-")
    return base or "unknown"


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "cv_jpegs"
    out_dir.mkdir(parents=True, exist_ok=True)

    people: list[Person] = [
        Person(
            name="Anna Morozova",
            location="Saint Petersburg, Russia",
            email="anna.morozova.dev@gmail.com",
            linkedin="linkedin.com/in/anna-morozova-backend",
            phone="+7 (812) 555-0142",
            accent="#26428b",
            education=[
                Education(
                    "ITMO University",
                    "Saint Petersburg, Russia",
                    "2014",
                    "2018",
                    "Bachelor's in Applied Mathematics and Computer Science",
                ),
                Education(
                    "Higher School of Economics",
                    "Moscow, Russia",
                    "2018",
                    "2020",
                    "Master's in Computer Science",
                ),
            ],
            work=[
                Work(
                    "Staff Software Engineer",
                    "Remote (EU)",
                    "Booking.com",
                    "Apr 2022",
                    "Present",
                    [
                        "Own critical pricing microservices and on-call rotations",
                        "Cut p95 latency by 38 percent via profiling and cache reshaping",
                        "Mentor junior engineers on distributed systems design",
                    ],
                ),
                Work(
                    "Senior Backend Engineer",
                    "Saint Petersburg, Russia",
                    "Ozon Tech",
                    "Jun 2019",
                    "Mar 2022",
                    [
                        "Built high-throughput catalog APIs in Go and Kotlin",
                        "Led Postgres sharding initiative for peak season traffic",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Open tracing toolkit for internal services",
                    "Maintainer",
                    "2021",
                    "2023",
                ),
            ],
            skills=[
                "*Languages*: Go, Kotlin, Python, SQL",
                "*Data*: PostgreSQL, Redis, Kafka, ClickHouse",
                "*Platform*: Kubernetes, Docker, Grafana, Prometheus",
                "*Practices*: SRE habits, incident reviews, RFC-driven design",
                "*Languages spoken*: Russian (native), English (C1)",
            ],
        ),
        Person(
            name="Dmitry Sokolov",
            location="Moscow, Russia",
            email="d.sokolov.qa@proton.me",
            linkedin="linkedin.com/in/dmitry-sokolov-qa",
            phone="+7 (495) 555-0199",
            accent="#0f6b4a",
            education=[
                Education(
                    "Bauman Moscow State Technical University",
                    "Moscow, Russia",
                    "2012",
                    "2016",
                    "Bachelor's in Computer-Aided Design",
                ),
            ],
            work=[
                Work(
                    "Lead QA Engineer",
                    "Moscow, Russia",
                    "Yandex",
                    "Jan 2020",
                    "Present",
                    [
                        "Quality strategy for search ranking services",
                        "Introduced contract tests between 12 teams",
                        "Built flaky-test triage dashboard in Looker",
                    ],
                ),
                Work(
                    "Senior QA Automation Engineer",
                    "Moscow, Russia",
                    "Mail.ru Group",
                    "Aug 2016",
                    "Dec 2019",
                    [
                        "Pytest and Java suites for web and mobile stacks",
                        "CI/CD gates in TeamCity and Jenkins",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Mutation testing pilot for payment APIs",
                    "Tech lead",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Testing*: pytest, TestNG, Playwright, k6",
                "*Infra*: Linux, Docker, Kubernetes basics",
                "*Data checks*: SQL, BigQuery, log-based assertions",
                "*Soft skills*: bilingual status meetings, blameless postmortems",
                "*Languages*: Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Elena Petrovskaya",
            location="Berlin, Germany",
            email="elena.petro.design@posteo.de",
            linkedin="linkedin.com/in/elena-petrovskaya-ux",
            phone="+49 30 555 7821",
            accent="#8b2635",
            education=[
                Education(
                    "Saint Petersburg State University",
                    "Saint Petersburg, Russia",
                    "2011",
                    "2015",
                    "Bachelor's in Graphic Design",
                ),
                Education(
                    "Berlin University of the Arts",
                    "Berlin, Germany",
                    "2015",
                    "2017",
                    "Master's in Communication Design",
                ),
            ],
            work=[
                Work(
                    "Principal Product Designer",
                    "Berlin, Germany",
                    "Zalando SE",
                    "Feb 2021",
                    "Present",
                    [
                        "Design vision for checkout and loyalty surfaces",
                        "Partner with research on inclusive sizing flows",
                        "Manage a team of five product designers",
                    ],
                ),
                Work(
                    "Senior UX Designer",
                    "Amsterdam, Netherlands",
                    "Booking.com",
                    "Sep 2017",
                    "Jan 2021",
                    [
                        "Experiment-led improvements on mobile booking path",
                        "Design system contributions in Figma",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Retail accessibility guidelines",
                    "Co-author",
                    "2022",
                    "2023",
                ),
            ],
            skills=[
                "*Design*: Figma, prototyping, workshop facilitation",
                "*Research*: moderated interviews, usability labs",
                "*Analytics*: Mixpanel, Amplitude, A/B test readouts",
                "*Systems*: token-based UI libraries",
                "*Languages*: Russian (native), English (C1), German (C1)",
            ],
        ),
        Person(
            name="Konstantin Alekseev",
            location="Yekaterinburg, Russia",
            email="k.alekseev.ml@yandex.ru",
            linkedin="linkedin.com/in/konstantin-alekseev-mlops",
            phone="+7 (343) 555-2204",
            accent="#4a2c7a",
            education=[
                Education(
                    "Ural Federal University",
                    "Yekaterinburg, Russia",
                    "2013",
                    "2019",
                    "Specialist degree in Radio Engineering",
                ),
            ],
            work=[
                Work(
                    "ML Platform Engineer",
                    "Remote",
                    "Skolkovo resident startup",
                    "Mar 2022",
                    "Present",
                    [
                        "Vertex AI and on-prem Kubeflow pipelines",
                        "Model registry with MLflow and great expectations checks",
                        "GPU scheduling policies for training jobs",
                    ],
                ),
                Work(
                    "Data Scientist",
                    "Yekaterinburg, Russia",
                    "EVRAZ",
                    "Jul 2019",
                    "Feb 2022",
                    [
                        "Predictive maintenance for rolling mills",
                        "Feature stores on Spark and Delta Lake",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Drift monitoring service",
                    "Owner",
                    "2023",
                    "Present",
                ),
            ],
            skills=[
                "*ML*: PyTorch, scikit-learn, XGBoost",
                "*MLOps*: Airflow, MLflow, Docker, Helm",
                "*Data*: Spark, Kafka, PostgreSQL",
                "*Cloud*: Yandex Cloud, partial AWS",
                "*Languages*: Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Maria Kuznetsova",
            location="London, United Kingdom",
            email="maria.k.pm@fastmail.com",
            linkedin="linkedin.com/in/maria-kuznetsova-pm",
            phone="+44 20 7946 0955",
            accent="#c45c00",
            education=[
                Education(
                    "Moscow School of Management SKOLKOVO",
                    "Moscow, Russia",
                    "2009",
                    "2011",
                    "MBA",
                ),
                Education(
                    "Moscow Institute of Physics and Technology",
                    "Moscow, Russia",
                    "2004",
                    "2009",
                    "Bachelor's and Master's in Applied Physics",
                ),
            ],
            work=[
                Work(
                    "Director of Product",
                    "London, United Kingdom",
                    "Monzo Bank",
                    "Aug 2020",
                    "Present",
                    [
                        "Roadmap for savings and investments products",
                        "Collaboration with regulators on UK disclosures",
                        "Hired and coached PMs across two squads",
                    ],
                ),
                Work(
                    "Senior Product Manager",
                    "Moscow, Russia",
                    "Tinkoff",
                    "Mar 2016",
                    "Jul 2020",
                    [
                        "Launched marketplace lending integrations",
                        "Drove OKR process for digital bank unit",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Cross-border payments discovery",
                    "Product sponsor",
                    "2021",
                    "2022",
                ),
            ],
            skills=[
                "*Product*: discovery, roadmapping, stakeholder management",
                "*Finance domain*: retail banking, lending, payments",
                "*Analytics*: SQL, Amplitude, Mixpanel",
                "*Leadership*: hiring loops, performance coaching",
                "*Languages*: Russian (native), English (C1)",
            ],
        ),
        Person(
            name="Nikolay Voronin",
            location="Novosibirsk, Russia",
            email="n.voronin.sec@icloud.com",
            linkedin="linkedin.com/in/nikolay-voronin-security",
            phone="+7 (383) 555-3310",
            accent="#14532d",
            education=[
                Education(
                    "Novosibirsk State University",
                    "Novosibirsk, Russia",
                    "2010",
                    "2014",
                    "Bachelor's in Information Security",
                ),
            ],
            work=[
                Work(
                    "Principal Security Engineer",
                    "Remote",
                    "Positive Technologies",
                    "Jun 2021",
                    "Present",
                    [
                        "Threat modeling for financial sector clients",
                        "Purple team exercises and detection engineering",
                        "Advisory on zero trust network segmentation",
                    ],
                ),
                Work(
                    "Security Analyst",
                    "Novosibirsk, Russia",
                    "Kaspersky Lab",
                    "Sep 2014",
                    "May 2021",
                    [
                        "Malware triage and reverse engineering",
                        "Customer incident response playbooks",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Workshop series on supply chain risks",
                    "Speaker",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Offensive*: penetration testing, red team support",
                "*Defensive*: SIEM rules, EDR tuning",
                "*Tooling*: Burp, Ghidra, Wireshark",
                "*Compliance*: ISO 27001 workshops",
                "*Languages*: Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Olga Stepanova",
            location="Helsinki, Finland",
            email="olga.stepanova.bi@helsinki.fi",
            linkedin="linkedin.com/in/olga-stepanova-analytics",
            phone="+358 40 555 7712",
            accent="#155e75",
            education=[
                Education(
                    "National Research University Higher School of Economics",
                    "Moscow, Russia",
                    "2016",
                    "2020",
                    "Bachelor's in Economics",
                ),
                Education(
                    "Aalto University",
                    "Espoo, Finland",
                    "2020",
                    "2022",
                    "Master's in Business Analytics",
                ),
            ],
            work=[
                Work(
                    "Senior Analytics Engineer",
                    "Helsinki, Finland",
                    "Wolt",
                    "Mar 2023",
                    "Present",
                    [
                        "dbt models for logistics KPIs",
                        "Self-serve datasets in Snowflake for product teams",
                        "Coaching analysts on experimentation hygiene",
                    ],
                ),
                Work(
                    "Business Intelligence Analyst",
                    "Helsinki, Finland",
                    "Supercell",
                    "Sep 2022",
                    "Feb 2023",
                    [
                        "Player cohort dashboards in Looker",
                        "ETL contracts with data platform team",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Metric catalog for growth squad",
                    "Driver",
                    "2024",
                    "Present",
                ),
            ],
            skills=[
                "*Stack*: Snowflake, dbt, BigQuery, Airflow",
                "*Viz*: Looker, Metabase",
                "*Code*: SQL, Python, R",
                "*Experimentation*: sequential testing basics",
                "*Languages*: Russian (native), English (C1), Finnish (B1)",
            ],
        ),
        Person(
            name="Pavel Gusev",
            location="Innopolis, Russia",
            email="pavel.gusev.embedded@innopolis.ru",
            linkedin="linkedin.com/in/pavel-gusev-embedded",
            phone="+7 (843) 555-4488",
            accent="#713f12",
            education=[
                Education(
                    "Innopolis University",
                    "Innopolis, Russia",
                    "2016",
                    "2020",
                    "Bachelor's in Computer Science",
                ),
            ],
            work=[
                Work(
                    "Embedded Software Lead",
                    "Kazan, Russia",
                    "Kamaz Digital",
                    "Apr 2022",
                    "Present",
                    [
                        "AUTOSAR Classic stack integration for new ECU",
                        "MISRA-C compliance reviews",
                        "Hardware-in-the-loop test benches",
                    ],
                ),
                Work(
                    "Firmware Engineer",
                    "Innopolis, Russia",
                    "Siemens Mobility R&D",
                    "Jul 2020",
                    "Mar 2022",
                    [
                        "C and Rust modules on ARM Cortex-M",
                        "CAN bus diagnostics tooling",
                    ],
                ),
            ],
            projects=[
                Project(
                    "OTA update hardening",
                    "Security reviewer",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Languages*: C, C++, Rust (embedded profile)",
                "*RTOS*: FreeRTOS, Zephyr exposure",
                "*Tooling*: Lauterbach, oscilloscope bring-up",
                "*Standards*: ISO 26262 awareness",
                "*Languages spoken*: Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Roman Belov",
            location="Dubai, United Arab Emirates",
            email="roman.belov.sre@outlook.com",
            linkedin="linkedin.com/in/roman-belov-sre",
            phone="+971 4 555 6680",
            accent="#1e3a5f",
            education=[
                Education(
                    "Tomsk State University",
                    "Tomsk, Russia",
                    "2008",
                    "2012",
                    "Bachelor's in Computer Science",
                ),
            ],
            work=[
                Work(
                    "Head of Infrastructure",
                    "Dubai, United Arab Emirates",
                    "Careem",
                    "Jan 2021",
                    "Present",
                    [
                        "Regional resilience program across three data centers",
                        "FinOps practice saving seven figures yearly",
                        "Chaos engineering game days for leadership",
                    ],
                ),
                Work(
                    "Staff Site Reliability Engineer",
                    "Moscow, Russia",
                    "Avito",
                    "Feb 2015",
                    "Dec 2020",
                    [
                        "On-call tooling and SLO dashboards",
                        "Postgresql operator rollout on Kubernetes",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Capacity forecasting model for ride demand",
                    "Sponsor",
                    "2022",
                    "2023",
                ),
            ],
            skills=[
                "*Infra*: Kubernetes, Terraform, Ansible",
                "*Observability*: Datadog, OpenTelemetry",
                "*Databases*: PostgreSQL, Cassandra basics",
                "*Culture*: incident command, blameless reviews",
                "*Languages*: Russian (native), English (C1), Arabic (A2)",
            ],
        ),
        Person(
            name="Svetlana Orlova",
            location="Vancouver, Canada",
            email="svetlana.orlova.data@telus.net",
            linkedin="linkedin.com/in/svetlana-orlova-data",
            phone="+1 604 555 9031",
            accent="#831843",
            education=[
                Education(
                    "Simon Fraser University",
                    "Burnaby, Canada",
                    "2015",
                    "2017",
                    "Master's in Statistics",
                ),
                Education(
                    "Lomonosov Moscow State University",
                    "Moscow, Russia",
                    "2011",
                    "2015",
                    "Bachelor's in Mechanics and Mathematics",
                ),
            ],
            work=[
                Work(
                    "Staff Data Scientist",
                    "Vancouver, Canada",
                    "Slack",
                    "Oct 2021",
                    "Present",
                    [
                        "Ranking models for search suggestions",
                        "Privacy-aware feature pipelines",
                        "Mentorship for IC4 scientists",
                    ],
                ),
                Work(
                    "Data Scientist",
                    "Seattle, United States",
                    "Amazon",
                    "Aug 2017",
                    "Sep 2021",
                    [
                        "Demand forecasting with deepAR variants",
                        "Notebook to production paths on SageMaker",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Fairness review for recommendation slice",
                    "Lead analyst",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Modeling*: PyTorch, transformers, causal inference basics",
                "*Engineering*: Spark, Airflow, feature stores",
                "*Stats*: Bayesian methods, experimental design",
                "*Communication*: exec summaries, crisp visual decks",
                "*Languages*: Russian (native), English (C1)",
            ],
        ),
        Person(
            name="Timur Ibragimov",
            location="Almaty, Kazakhstan",
            email="timur.ibragimov.fintech@gmail.com",
            linkedin="linkedin.com/in/timur-ibragimov-backend",
            phone="+7 727 555 4401",
            accent="#065f46",
            education=[
                Education(
                    "Al-Farabi Kazakh National University",
                    "Almaty, Kazakhstan",
                    "2014",
                    "2018",
                    "Bachelor's in Information Systems",
                ),
            ],
            work=[
                Work(
                    "Engineering Manager",
                    "Almaty, Kazakhstan",
                    "Kaspi.kz",
                    "May 2022",
                    "Present",
                    [
                        "Leads payment routing and settlement squad",
                        "Partnered with central bank on instant payment APIs",
                        "Performance calibrations for fifteen engineers",
                    ],
                ),
                Work(
                    "Senior Software Engineer",
                    "Almaty, Kazakhstan",
                    "Freedom Bank",
                    "Mar 2018",
                    "Apr 2022",
                    [
                        "Java microservices for card processing",
                        "Oracle to PostgreSQL migration slice",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Idempotent ledger writer service",
                    "Architect",
                    "2023",
                    "Present",
                ),
            ],
            skills=[
                "*Backend*: Java, Spring, Kotlin",
                "*Data*: PostgreSQL, Kafka, Debezium",
                "*Reliability*: outbox pattern, sagas",
                "*Leadership*: quarterly planning, staffing models",
                "*Languages*: Kazakh (native), Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Viktoria Nazarova",
            location="Tbilisi, Georgia",
            email="viktoria.nazarova.pm@proton.me",
            linkedin="linkedin.com/in/viktoria-nazarova-product",
            phone="+995 555 771144",
            accent="#7c2d12",
            education=[
                Education(
                    "Tbilisi State University",
                    "Tbilisi, Georgia",
                    "2012",
                    "2016",
                    "Bachelor's in Business Administration",
                ),
            ],
            work=[
                Work(
                    "Group Product Manager",
                    "Remote",
                    "Grammarly",
                    "Jul 2021",
                    "Present",
                    [
                        "AI writing assistance roadmap for teams",
                        "Pricing and packaging experiments",
                        "Cross-time-zone rituals for product trio",
                    ],
                ),
                Work(
                    "Product Manager",
                    "Kyiv, Ukraine",
                    "GitLab",
                    "Jan 2018",
                    "Jun 2021",
                    [
                        "CI/CD analytics features",
                        "Enterprise customer advisory board",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Responsible AI disclosure templates",
                    "Contributor",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Discovery*: JTBD interviews, opportunity solution trees",
                "*Delivery*: Scrum, cross-functional facilitation",
                "*Tools*: Jira, Productboard, Amplitude",
                "*Storytelling*: board decks, narrative testing",
                "*Languages*: Georgian (native), Russian (C1), English (C1)",
            ],
        ),
        Person(
            name="Yaroslav Denisov",
            location="Warsaw, Poland",
            email="yaroslav.denisov.infra@wp.pl",
            linkedin="linkedin.com/in/yaroslav-denisov-cloud",
            phone="+48 22 555 8890",
            accent="#312e81",
            education=[
                Education(
                    "Kyiv Polytechnic Institute",
                    "Kyiv, Ukraine",
                    "2013",
                    "2017",
                    "Bachelor's in Telecommunications",
                ),
            ],
            work=[
                Work(
                    "Cloud Architect",
                    "Warsaw, Poland",
                    "Snowflake",
                    "Feb 2022",
                    "Present",
                    [
                        "Reference architectures for regulated EU customers",
                        "Workshops on data mesh adoption",
                        "Edge security patterns with private link",
                    ],
                ),
                Work(
                    "Senior DevOps Engineer",
                    "Krakow, Poland",
                    "Oracle Cloud",
                    "Jun 2017",
                    "Jan 2022",
                    [
                        "OCI landing zones with Terraform modules",
                        "Golden images and patching automation",
                    ],
                ),
            ],
            projects=[
                Project(
                    "FinOps playbook for analytics warehouses",
                    "Author",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Cloud*: AWS, GCP, OCI cross-vendor patterns",
                "*IaC*: Terraform, Pulumi exposure",
                "*Security*: IAM boundaries, secrets rotation",
                "*Data*: Snowflake, BigQuery networking",
                "*Languages*: Ukrainian (native), Russian (C1), English (C1), Polish (B1)",
            ],
        ),
        Person(
            name="Zoya Karpova",
            location="Tel Aviv, Israel",
            email="zoya.karpova.mobile@gmail.com",
            linkedin="linkedin.com/in/zoya-karpova-ios",
            phone="+972 3 555 9020",
            accent="#9f1239",
            education=[
                Education(
                    "Technion - Israel Institute of Technology",
                    "Haifa, Israel",
                    "2015",
                    "2019",
                    "Bachelor's in Computer Science",
                ),
            ],
            work=[
                Work(
                    "iOS Tech Lead",
                    "Tel Aviv, Israel",
                    "Monday.com",
                    "Aug 2021",
                    "Present",
                    [
                        "SwiftUI adoption for calendar-heavy modules",
                        "Performance budgets on main thread",
                        "Code review culture and Swift lint rules",
                    ],
                ),
                Work(
                    "Senior iOS Developer",
                    "Tel Aviv, Israel",
                    "Wix",
                    "Apr 2019",
                    "Jul 2021",
                    [
                        "UIKit to SwiftUI bridge patterns",
                        "Unit and snapshot testing pipelines",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Offline-first document sync",
                    "Feature owner",
                    "2022",
                    "2023",
                ),
            ],
            skills=[
                "*iOS*: Swift, SwiftUI, Combine",
                "*Quality*: XCTest, snapshot tests, TestFlight",
                "*Tooling*: Xcode, Instruments",
                "*Architecture*: MVVM, coordinators",
                "*Languages*: Russian (native), Hebrew (C1), English (C1)",
            ],
        ),
        Person(
            name="Artyom Savelyev",
            location="Krasnodar, Russia",
            email="artyom.savelyev.agritech@mail.ru",
            linkedin="linkedin.com/in/artyom-savelyev-robotics",
            phone="+7 (861) 555-6612",
            accent="#365314",
            education=[
                Education(
                    "Kuban State Agrarian University",
                    "Krasnodar, Russia",
                    "2011",
                    "2015",
                    "Bachelor's in Agricultural Engineering",
                ),
                Education(
                    "Skolkovo Institute of Science and Technology",
                    "Moscow, Russia",
                    "2015",
                    "2017",
                    "Master's in Data Science",
                ),
            ],
            work=[
                Work(
                    "Robotics Product Owner",
                    "Krasnodar, Russia",
                    "Cognitive Pilot",
                    "Apr 2020",
                    "Present",
                    [
                        "Autonomous tractor route planning backlog",
                        "Pilot programs with large agro holdings",
                        "Hardware and ML tradeoff decisions",
                    ],
                ),
                Work(
                    "Field Data Scientist",
                    "Rostov-on-Don, Russia",
                    "Rosagrotrader",
                    "Jul 2017",
                    "Mar 2020",
                    [
                        "Satellite imagery yield models",
                        "IoT soil sensor integrations",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Safety certification prep for EU pilots",
                    "Coordinator",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*Robotics*: ROS basics, sensor fusion intro",
                "*ML*: computer vision pipelines, geospatial data",
                "*Product*: roadmap prioritization with agronomists",
                "*Ops*: field trial logistics",
                "*Languages*: Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Boris Myasnikov",
            location="Chicago, United States",
            email="boris.myasnikov.devops@hey.com",
            linkedin="linkedin.com/in/boris-myasnikov-devops",
            phone="+1 312 555 7710",
            accent="#115e59",
            education=[
                Education(
                    "University of Illinois Chicago",
                    "Chicago, United States",
                    "2014",
                    "2016",
                    "Master's in Computer Science",
                ),
            ],
            work=[
                Work(
                    "Director of Developer Platforms",
                    "Chicago, United States",
                    "Grubhub",
                    "Nov 2021",
                    "Present",
                    [
                        "Internal developer portal on Backstage",
                        "Golden paths for service creation",
                        "Budget ownership for CI minutes and artifacts",
                    ],
                ),
                Work(
                    "Principal DevOps Engineer",
                    "Chicago, United States",
                    "Groupon",
                    "May 2016",
                    "Oct 2021",
                    [
                        "EKS migration from legacy VMs",
                        "GitHub Actions standardization",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Paved road for canary deployments",
                    "Executive sponsor",
                    "2022",
                    "2023",
                ),
            ],
            skills=[
                "*Platforms*: Kubernetes, service mesh evaluation",
                "*CI/CD*: GitHub Actions, Argo CD",
                "*Culture*: platform as product mindset",
                "*Security*: SSO, secret scanning, SBOM pilots",
                "*Languages*: Russian (native), English (C1)",
            ],
        ),
        Person(
            name="Catherine Volskaya",
            location="Dublin, Ireland",
            email="catherine.volskaya.support@protonmail.com",
            linkedin="linkedin.com/in/catherine-volskaya-customer-success",
            phone="+353 1 555 7740",
            accent="#4338ca",
            education=[
                Education(
                    "Trinity College Dublin",
                    "Dublin, Ireland",
                    "2012",
                    "2016",
                    "Bachelor's in Psychology",
                ),
            ],
            work=[
                Work(
                    "Director of Customer Success",
                    "Dublin, Ireland",
                    "Intercom",
                    "Mar 2020",
                    "Present",
                    [
                        "Global health scores for mid-market accounts",
                        "Partnered with product on churn drivers",
                        "Scaled onboarding playbooks across three regions",
                    ],
                ),
                Work(
                    "Customer Success Manager",
                    "Dublin, Ireland",
                    "HubSpot",
                    "Aug 2016",
                    "Feb 2020",
                    [
                        "Quarterly business reviews for SaaS logos",
                        "Advocated for feature requests with product council",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Voice-of-customer loop for AI features",
                    "Lead",
                    "2023",
                    "2024",
                ),
            ],
            skills=[
                "*CS*: onboarding, renewals, expansion plays",
                "*Tools*: Salesforce, Gainsight, Zendesk",
                "*Analytics*: cohort reporting, KPI trees",
                "*Leadership*: manager of managers track",
                "*Languages*: Russian (C1), English (C1), Irish (basic)",
            ],
        ),
        Person(
            name="Denis Golubev",
            location="Samara, Russia",
            email="denis.golubev.gamedev@samara.net",
            linkedin="linkedin.com/in/denis-golubev-gameplay",
            phone="+7 (846) 555-8891",
            accent="#6d28d9",
            education=[
                Education(
                    "Samara University",
                    "Samara, Russia",
                    "2009",
                    "2013",
                    "Bachelor's in Software Engineering",
                ),
            ],
            work=[
                Work(
                    "Lead Gameplay Programmer",
                    "Limassol, Cyprus",
                    "Wargaming",
                    "Jun 2019",
                    "Present",
                    [
                        "Vehicle handling systems in C++",
                        "Multiplayer desync debugging",
                        "Mentoring gameplay interns",
                    ],
                ),
                Work(
                    "Gameplay Programmer",
                    "Samara, Russia",
                    "Allods Team",
                    "Oct 2013",
                    "May 2019",
                    [
                        "Combat abilities scripting",
                        "Profiler-driven frame budgets",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Competitive mode prototype",
                    "Technical lead",
                    "2022",
                    "2023",
                ),
            ],
            skills=[
                "*Engine*: Unreal and proprietary engines",
                "*Languages*: C++, Python tooling",
                "*Networking*: replication awareness",
                "*Process*: cross-discipline reviews with designers",
                "*Languages spoken*: Russian (native), English (B2)",
            ],
        ),
        Person(
            name="Ekaterina Filippova",
            location="Singapore",
            email="ekaterina.filippova.finance@icloud.com",
            linkedin="linkedin.com/in/ekaterina-filippova-fpna",
            phone="+65 6555 1209",
            accent="#0c4a6e",
            education=[
                Education(
                    "National University of Singapore",
                    "Singapore",
                    "2016",
                    "2018",
                    "Master's in Finance",
                ),
                Education(
                    "Finance Academy under the Government of RF",
                    "Moscow, Russia",
                    "2012",
                    "2016",
                    "Bachelor's in Finance",
                ),
            ],
            work=[
                Work(
                    "VP Finance, Planning and Analysis",
                    "Singapore",
                    "Sea Limited",
                    "Jan 2021",
                    "Present",
                    [
                        "Quarterly forecasting for regional commerce unit",
                        "Board-ready variance narratives",
                        "Partnered with data team on metric governance",
                    ],
                ),
                Work(
                    "Senior FP&A Analyst",
                    "Singapore",
                    "Grab",
                    "Jun 2018",
                    "Dec 2020",
                    [
                        "Driver incentive ROI models",
                        "Scenario planning templates",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Rolling forecast automation in Anaplan",
                    "Owner",
                    "2023",
                    "Present",
                ),
            ],
            skills=[
                "*FP&A*: budgeting, long-range models",
                "*Tools*: Excel, Anaplan, Power BI",
                "*Accounting bridge*: IFRS basics with controllers",
                "*Stakeholders*: regional GMs, investors",
                "*Languages*: Russian (native), English (C1), Mandarin (A2)",
            ],
        ),
        Person(
            name="Felix Kharitonov",
            location="Stockholm, Sweden",
            email="felix.kharitonov.audio@hey.com",
            linkedin="linkedin.com/in/felix-kharitonov-audio",
            phone="+46 8 555 9940",
            accent="#9a3412",
            education=[
                Education(
                    "Royal Institute of Technology",
                    "Stockholm, Sweden",
                    "2015",
                    "2020",
                    "Master's in Media Technology",
                ),
            ],
            work=[
                Work(
                    "Principal Audio DSP Engineer",
                    "Stockholm, Sweden",
                    "Spotify",
                    "Mar 2022",
                    "Present",
                    [
                        "Low-latency playback paths on embedded speakers",
                        "Collaboration with loudness normalization research",
                        "Patent filings on stream-aware EQ",
                    ],
                ),
                Work(
                    "Audio Software Engineer",
                    "Stockholm, Sweden",
                    "Epic Games",
                    "Aug 2020",
                    "Feb 2022",
                    [
                        "Spatial audio middleware integration",
                        "Console-specific tuning for headphones",
                    ],
                ),
            ],
            projects=[
                Project(
                    "Open source metering plugin",
                    "Maintainer",
                    "2021",
                    "Present",
                ),
            ],
            skills=[
                "*DSP*: FIR and IIR design, SIMD tuning",
                "*Languages*: C++, JUCE framework",
                "*Platforms*: Android, iOS, desktop audio stacks",
                "*Listening*: blind test methodology",
                "*Languages spoken*: Russian (native), English (C1), Swedish (B2)",
            ],
        ),
    ]

    if len(people) != 20:
        print("Expected 20 people.", file=sys.stderr)
        sys.exit(1)

    cv_typ = root / "cv.typ"
    cv_typ.write_text(render_cv(people[0]), encoding="utf-8")

    tmp_typ = root / "_cv_build.typ"
    tmp_png = root / "_cv_build.png"
    try:
        for person in people:
            tmp_typ.write_text(render_cv(person), encoding="utf-8")
            subprocess.run(
                ["typst", "compile", str(tmp_typ), str(tmp_png)],
                check=True,
                cwd=str(root),
            )
            jpg = out_dir / f"{safe_filename(person.name)}.jpg"
            subprocess.run(
                ["sips", "-s", "format", "jpeg", str(tmp_png), "--out", str(jpg)],
                check=True,
            )
            print(jpg)
    finally:
        tmp_typ.unlink(missing_ok=True)
        tmp_png.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
