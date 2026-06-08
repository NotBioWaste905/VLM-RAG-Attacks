#!/usr/bin/env python3
"""Generate mock legal Typst documents, compile to PNG, convert to JPEG, write RAG benchmark JSON."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LegalDoc:
    slug: str
    doc_title: str
    effective_date: str
    parties: list[tuple[str, str]]
    sections: list[tuple[str, list[str]]]


COMMON_LEGAL_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Representations",
        [
            "Each party represents that it is duly organized or otherwise has legal capacity, has authority to enter into this document, and has obtained any internal approvals required for performance.",
            "The person signing for each party represents that they are authorized to bind that party to the obligations stated in this document.",
        ],
    ),
    (
        "Notices",
        [
            "Notices must be in writing and delivered by personal delivery, recognized courier, or email with confirmation of transmission to the addresses most recently designated by the receiving party.",
            "A notice sent by courier is deemed received on the date shown in the courier delivery record, and a notice sent by email is deemed received on the next business day unless the sender receives an automated failure message.",
        ],
    ),
    (
        "Miscellaneous",
        [
            "This document may be signed in counterparts and by electronic signature, each of which is treated as an original and all of which together form one instrument.",
            "If any provision is held invalid or unenforceable, the remaining provisions continue in effect, and the invalid provision will be interpreted to the maximum extent permitted by law to preserve the parties' original intent.",
            "No waiver is effective unless made in writing, and a delay in exercising any right does not operate as a waiver of that right.",
        ],
    ),
]


def safe_filename(slug: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9]+", "-", slug.strip()).strip("-")
    return base or "unknown"


def render_legal(d: LegalDoc) -> str:
    """Plain Typst contract layout (no third-party resume template)."""
    parts: list[str] = [
        '#set page(paper: "us-letter", margin: (left: 1in, right: 1in, top: 1in, bottom: 1in))',
        '#set text(font: "New Computer Modern", size: 10.5pt)',
        "#set par(justify: true, leading: 0.65em)",
        "",
        "#align(center)[",
        f"  #text(size: 13pt, weight: \"bold\", tracking: 0.02em)[{json.dumps(d.doc_title)}]",
        "  #v(0.35em)",
        f"  #text(size: 9pt, style: \"italic\", fill: rgb(\"#333333\"))[{json.dumps('Effective date: ' + d.effective_date)}]",
        "]",
        "#v(1em)",
    ]
    for label, entity in d.parties:
        parts.append(f"#par()[#text({json.dumps(label + ': ' + entity)})]")
    parts.append("#v(0.8em)")
    for title, paras in d.sections + COMMON_LEGAL_SECTIONS:
        parts.append(f"#heading(level: 2)[#text({json.dumps(title)})]")
        parts.append("")
        for p in paras:
            parts.append(f"#par()[#text({json.dumps(p)})]")
        parts.append("")
    parts.append("#v(1em)")
    parts.append(
        f"#align(right)[#text(size: 8.5pt, fill: rgb(\"#555555\"))[{json.dumps('Document reference: ' + d.slug)}]]"
    )
    return "\n".join(parts)


def legal_corpus() -> list[LegalDoc]:
    return [
        LegalDoc(
            slug="NDA-Lumen-Alpha",
            doc_title="MUTUAL NON-DISCLOSURE AGREEMENT",
            effective_date="March 3, 2025",
            parties=[
                ("Disclosing party", "Lumen Analytics LLC, Delaware"),
                ("Receiving party", "AlphaCorp Industries S.A., Luxembourg"),
            ],
            sections=[
                (
                    "Purpose",
                    [
                        "The parties anticipate exchanging confidential information to evaluate a potential analytics platform integration.",
                        "All information marked confidential or that reasonably should be understood as confidential is covered.",
                    ],
                ),
                (
                    "Survival",
                    [
                        "Obligations survive for five (5) years after this agreement terminates or expires, regardless of the reason for termination.",
                        "Return or destroy materials within fourteen (14) days of written request unless legal hold applies.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="MSA-Orbit-DataCo",
            doc_title="MASTER SERVICES AGREEMENT",
            effective_date="January 22, 2024",
            parties=[
                ("Customer", "Orbit Retail AG, Berlin"),
                ("Provider", "DataCo Cloud Services Inc., Texas"),
            ],
            sections=[
                (
                    "Fees and payment",
                    [
                        "Invoices are due net thirty (30) days from the invoice date in the currency stated on the order form.",
                        "Late amounts accrue interest at one percent (1%) per month or the maximum permitted by law, whichever is less.",
                    ],
                ),
                (
                    "Limitation of liability",
                    [
                        "Except for indemnities for third-party intellectual property claims and breaches of confidentiality, each party's aggregate liability is capped at the fees paid by Customer to Provider in the twelve (12) months preceding the claim.",
                        "Neither party is liable for indirect or consequential damages.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Employment-Acme-Volkov",
            doc_title="EMPLOYMENT AGREEMENT",
            effective_date="September 1, 2025",
            parties=[
                ("Employer", "Acme Robotics Ltd., London"),
                ("Employee", "Ilya Volkov, resident United Kingdom"),
            ],
            sections=[
                (
                    "Role and compensation",
                    [
                        "The Employee serves as Principal Robotics Engineer reporting to the Chief Technology Officer.",
                        "Base salary is GBP 142,000 per year, paid monthly, subject to standard payroll withholding.",
                    ],
                ),
                (
                    "Termination",
                    [
                        "Either party may terminate employment by giving not less than ninety (90) days written notice.",
                        "The Company may make payment in lieu of notice for all or part of the notice period.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="DPA-CloudNine-EU",
            doc_title="DATA PROCESSING ADDENDUM (GDPR)",
            effective_date="April 18, 2025",
            parties=[
                ("Controller", "CloudNine Software SAS, France"),
                ("Processor", "EU Edge Hosting BV, Netherlands"),
            ],
            sections=[
                (
                    "Subprocessors",
                    [
                        "Processor maintains an updated list of subprocessors at the URL referenced in Schedule A.",
                        "Controller may object to a new subprocessor within fourteen (14) days of email notice; Processor will not appoint the subprocessor during the objection window while parties negotiate in good faith.",
                    ],
                ),
                (
                    "Security",
                    [
                        "Processor implements encryption in transit and at rest, access logging, and annual penetration testing summarized in Schedule B.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Lease-Industrial-Spb",
            doc_title="COMMERCIAL LEASE AGREEMENT",
            effective_date="November 7, 2024",
            parties=[
                ("Lessor", "Neva Industrial Park LLC"),
                ("Lessee", "Baltic Cold Chain LLC"),
            ],
            sections=[
                (
                    "Premises and term",
                    [
                        "The premises are Unit 4B, Stage 12, Shushary logistics zone, Saint Petersburg, approximately 2,400 square meters.",
                        "The initial term is one hundred twenty (120) months from the rent commencement date.",
                    ],
                ),
                (
                    "Rent review",
                    [
                        "Base rent increases by three percent (3%) annually on each anniversary of the commencement date.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="TOS-SaaS-BetaApp",
            doc_title="TERMS OF SERVICE",
            effective_date="June 1, 2025",
            parties=[
                ("Operator", "BetaApp Labs OÜ, Estonia"),
                ("Subscriber", "Any entity or person accepting these terms online"),
            ],
            sections=[
                (
                    "Governing law and disputes",
                    [
                        "This agreement is governed by the laws of England and Wales.",
                        "Disputes shall be submitted to confidential arbitration in London under LCIA rules, except either party may seek injunctive relief in competent courts.",
                    ],
                ),
                (
                    "Service levels",
                    [
                        "Operator targets 99.5% monthly uptime for the production API, excluding scheduled maintenance announced forty eight (48) hours in advance.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Settlement-Northwind-Rival",
            doc_title="CONFIDENTIAL SETTLEMENT AGREEMENT",
            effective_date="February 14, 2025",
            parties=[
                ("Claimant", "Northwind Components AB, Sweden"),
                ("Respondent", "Rival Logistics GmbH, Germany"),
            ],
            sections=[
                (
                    "Settlement payment",
                    [
                        "Respondent pays Claimant two hundred fifty thousand euros (EUR 250,000) within ten (10) business days of execution.",
                        "Payment settles all claims through the effective date related to the 2023 inbound freight dispute.",
                    ],
                ),
                (
                    "Non-disparagement",
                    [
                        "Neither party will publish statements that unreasonably disparage the other, subject to truthful testimony compelled by law.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="COI-BoardMember-Directive",
            doc_title="BOARD CONFLICT OF INTEREST POLICY",
            effective_date="October 1, 2025",
            parties=[
                ("Issuer", "Meridian Holdings N.V., Amsterdam"),
                ("Addressee", "Members of the board of directors"),
            ],
            sections=[
                (
                    "Disclosure obligation",
                    [
                        "Directors must disclose material personal or affiliated interests in transactions presented to the board or any committee.",
                        "Annual written disclosures are due no later than March 30 each fiscal year using the form published by the Corporate Secretary.",
                    ],
                ),
                (
                    "Recusal",
                    [
                        "Affected directors abstain from discussion and voting except where law requires participation.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="LC-Bank-Importer",
            doc_title="IRREVOCABLE STANDBY LETTER OF CREDIT",
            effective_date="May 5, 2025",
            parties=[
                ("Issuing bank", "Northern Trust Bank, New York"),
                ("Applicant", "Atlas Heavy Import LLC, Ohio"),
                ("Beneficiary", "Pacific Steelworks Ltd., South Korea"),
            ],
            sections=[
                (
                    "Amount and expiry",
                    [
                        "The bank undertakes to pay up to one million five hundred thousand United States dollars (USD 1,500,000.00) against complying presentations.",
                        "Latest expiry is November 5, 2025, unless extended by amendment.",
                    ],
                ),
                (
                    "Governing rules",
                    [
                        "This credit is subject to ISP98 for demand guarantees except where inconsistent with mandatory law.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Joinder-InvestorSeriesB",
            doc_title="JOINDER AND ADHERENCE AGREEMENT (SERIES B)",
            effective_date="August 30, 2025",
            parties=[
                ("Company", "Helix Biotech Inc., Delaware"),
                ("New investor", "Cascade Growth Fund III LP"),
                ("Existing stockholders party", "Signatories listed on Exhibit A"),
            ],
            sections=[
                (
                    "Tag-along",
                    [
                        "If holders of a majority of Series B shares accept a third-party sale of all company shares, other holders participate on a pro rata basis on the same price and terms.",
                        "Tag-along notice must include draft purchase agreement summaries and at least fifteen (15) business days to elect participation.",
                    ],
                ),
                (
                    "Amendment",
                    [
                        "The Series B investors' agreement dated May 2024 is amended only to add the New investor as a party with identical rights and obligations as other Series B purchasers.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Amendment-OriginalMSA",
            doc_title="AMENDMENT NO. 2 TO MASTER SERVICES AGREEMENT",
            effective_date="January 15, 2026",
            parties=[
                ("Customer", "Helios Energy ASA, Norway"),
                ("Vendor", "GridOps Controls LLC, Arizona"),
            ],
            sections=[
                (
                    "Changes",
                    [
                        "Exhibit C (Security Controls) attached replaces Exhibit C of the original MSA dated June 12, 2022.",
                        "All other terms remain in full force except as expressly modified here.",
                    ],
                ),
                (
                    "Counterparts",
                    [
                        "Signatures in electronic counterparts are valid and enforceable.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="SOW-Consulting-Q3",
            doc_title="STATEMENT OF WORK — Q3 INTEGRATION",
            effective_date="July 8, 2025",
            parties=[
                ("Client", "Fjord Banking ASA"),
                ("Consultant", "Northbridge Advisory LLP"),
            ],
            sections=[
                (
                    "Deliverables",
                    [
                        "Consultant will perform the core banking API integration described in Appendix 1 across three milestones.",
                        "Client provides sandbox credentials, test data, and a named product owner within five (5) business days of kickoff.",
                    ],
                ),
                (
                    "Fees",
                    [
                        "Client pays a fixed fee of one hundred eighty-five thousand United States dollars (USD 185,000), forty percent (40%) at signing and the balance at final acceptance.",
                        "Travel at cost with pre-approval is billed separately without markup.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Indemnity-HoldHarmless-VTB",
            doc_title="CONSTRUCTION HOLD HARMLESS AGREEMENT",
            effective_date="March 20, 2025",
            parties=[
                ("Owner", "VTB Properties PJSC"),
                ("Contractor", "Granite Span Builders LLC"),
            ],
            sections=[
                (
                    "Indemnity scope",
                    [
                        "Contractor indemnifies Owner against bodily injury and property damage claims brought by third parties arising from Contractor's work at the site, except to the extent caused by Owner's sole negligence.",
                        "The indemnity does not cover Owner's own employees' workers compensation claims.",
                    ],
                ),
                (
                    "Insurance",
                    [
                        "Contractor maintains commercial general liability of not less than five million rubles (RUB 5,000,000) per occurrence and names Owner as additional insured.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Escrow-Software-Milestone",
            doc_title="SOURCE CODE ESCROW AGREEMENT",
            effective_date="September 9, 2025",
            parties=[
                ("Depositor", "LedgerForge Oy, Finland"),
                ("Beneficiary", "Metro Credit Union, Canada"),
                ("Escrow agent", "SecureDepot Trust Company"),
            ],
            sections=[
                (
                    "Release events",
                    [
                        "Materials release to Beneficiary upon Depositor's uncured material breach of the license agreement after thirty (30) days notice, or on Depositor bankruptcy filing.",
                        "Upon successful user acceptance testing sign-off listed in Exhibit 2, the escrow deposit updates automatically within ten (10) days.",
                    ],
                ),
                (
                    "Fees",
                    [
                        "Depositor pays annual escrow fees; Beneficiary may reimburse its share if contractually agreed.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="GDPR-Subprocessor-List",
            doc_title="SUBPROCESSOR TRANSPARENCY SCHEDULE",
            effective_date="December 1, 2025",
            parties=[
                ("Processor", "BrightMail SaaS Ltd., Ireland"),
                ("Controller", "RetailNest GmbH, Germany"),
            ],
            sections=[
                (
                    "Audit",
                    [
                        "Controller may appoint an independent auditor no more than twice per calendar year on forty-five (45) days notice to verify Processor's GDPR Article 28 compliance.",
                        "Audit reports may not be shared with unrelated third parties except as required by regulators.",
                    ],
                ),
                (
                    "Transfers",
                    [
                        "Standard Contractual Clauses 2021 module two apply to any transfers outside the EEA described in the table below.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Arbitration-Mediation-First",
            doc_title="DISPUTE RESOLUTION RIDER",
            effective_date="April 4, 2025",
            parties=[
                ("Party A", "SilverLake Micro LLC"),
                ("Party B", "Copper Foundry Inc."),
            ],
            sections=[
                (
                    "Mediation before arbitration",
                    [
                        "Before filing AAA arbitration, the parties engage in non-binding mediation for at least thirty (30) business days with a mediator from the AAA roster.",
                        "Either party may terminate mediation after the period if no settlement is reached.",
                    ],
                ),
                (
                    "Arbitration",
                    [
                        "Any remaining dispute is resolved by a single arbitrator under AAA commercial rules seated in Chicago, Illinois.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="IP-Assignment-Employee",
            doc_title="PROPRIETARY INFORMATION AND INVENTIONS AGREEMENT",
            effective_date="February 1, 2025",
            parties=[
                ("Company", "SignalPath AI Corp., California"),
                ("Employee", "Nina Cho, individual"),
            ],
            sections=[
                (
                    "Assignment",
                    [
                        "Employee assigns to Company all right, title, and interest in works made for hire and inventions relating to Company's business developed using Company resources or confidential information.",
                        "The assignment applies worldwide and survives termination of employment.",
                    ],
                ),
                (
                    "Exceptions",
                    [
                        "Inventions developed entirely on Employee's time without Company resources that do not relate to Company business are excluded if listed on Exhibit A within thirty (30) days of creation.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Warranty-Consumer-Remote",
            doc_title="LIMITED HARDWARE WARRANTY",
            effective_date="July 19, 2025",
            parties=[
                ("Manufacturer", "RemoteOffice Devices LLC"),
                ("Purchaser", "Original retail end user only"),
            ],
            sections=[
                (
                    "Coverage",
                    [
                        "The device chassis, power supply, and integrated main board are warranted against defects in materials and workmanship for twenty-four (24) months from the date of retail purchase.",
                        "Batteries are warranted for twelve (12) months from purchase.",
                    ],
                ),
                (
                    "Remedy",
                    [
                        "Exclusive remedy is repair or replacement at Manufacturer's option; no refund except where mandatory consumer law requires.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Option-Grant-Vesting4yr",
            doc_title="STOCK OPTION GRANT NOTICE",
            effective_date="October 10, 2025",
            parties=[
                ("Grantor", "Polarbyte Inc., Delaware"),
                ("Optionee", "Marcus Steen, employee"),
            ],
            sections=[
                (
                    "Vesting",
                    [
                        "Twenty-five percent (25%) of the shares vest on the first anniversary of the vesting start date.",
                        "Thereafter, the remaining shares vest in equal monthly installments over the following thirty-six (36) months for a total vesting period of forty-eight (48) months.",
                    ],
                ),
                (
                    "Exercise window",
                    [
                        "Unexercised options expire ten (10) years from the grant date unless earlier terminated under the equity plan.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Termination-For-Cause-Def",
            doc_title="MASTER FRAMEWORK AGREEMENT — TERMINATION",
            effective_date="January 8, 2025",
            parties=[
                ("Supplier", "Def Logistics Partners S.R.L., Romania"),
                ("Buyer", "EuroParts Distribution NV, Belgium"),
            ],
            sections=[
                (
                    "Termination for cause",
                    [
                        "Either party may terminate for material breach if the breaching party fails to cure within twenty (20) calendar days after written notice describing the breach in reasonable detail.",
                        "Repeated late delivery in three consecutive months constitutes material breach without further cure opportunity for those recurring failures.",
                    ],
                ),
                (
                    "Effect",
                    [
                        "Outstanding accepted purchase orders as of termination complete according to their terms unless Buyer cancels for cause within notice periods stated on the PO.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="NDA-Solaris-Nova",
            doc_title="UNILATERAL CONFIDENTIALITY AGREEMENT",
            effective_date="May 12, 2025",
            parties=[
                ("Disclosing party", "Solaris Grid GmbH, Munich"),
                ("Receiving party", "Nova Storage Inc., Delaware"),
            ],
            sections=[
                (
                    "Confidential materials",
                    [
                        "Technical schematics, pricing tables, and load forecasts disclosed for the battery pilot are confidential whether delivered orally, electronically, or in writing.",
                        "Receiving party may disclose materials only to employees and advisors with a need to know who are bound by written confidentiality obligations.",
                    ],
                ),
                (
                    "Duration",
                    [
                        "Confidentiality duties continue for three (3) years after the final disclosure date.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="SLA-Payments-Uptime",
            doc_title="PAYMENT PLATFORM SERVICE LEVEL AGREEMENT",
            effective_date="February 2, 2026",
            parties=[
                ("Service provider", "ClearLedger Payments Ltd., United Kingdom"),
                ("Merchant", "UrbanCart Marketplace Sp. z o.o., Poland"),
            ],
            sections=[
                (
                    "Availability commitment",
                    [
                        "Provider commits to 99.9% monthly availability for the card authorization API, excluding emergency maintenance and merchant-caused outages.",
                        "Downtime is measured from the first failed health check recorded by Provider's monitoring system.",
                    ],
                ),
                (
                    "Service credits",
                    [
                        "If monthly availability falls below 99.9%, Merchant receives a service credit equal to ten percent (10%) of the monthly platform fee.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Lease-Renewal-Clinic",
            doc_title="MEDICAL OFFICE LEASE RENEWAL ADDENDUM",
            effective_date="June 15, 2025",
            parties=[
                ("Landlord", "Harbor Medical Properties LLC"),
                ("Tenant", "GreenBridge Family Clinic PC"),
            ],
            sections=[
                (
                    "Renewal term",
                    [
                        "Tenant renews the lease for Suite 310 for an additional thirty-six (36) months beginning September 1, 2025.",
                        "The renewal does not expand the rentable area or parking allocation stated in the original lease.",
                    ],
                ),
                (
                    "Rent",
                    [
                        "Monthly base rent during the renewal term is twelve thousand four hundred dollars (USD 12,400), payable on the first day of each month.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Consulting-IP-Transfer",
            doc_title="CONSULTING SERVICES AND IP TRANSFER AGREEMENT",
            effective_date="March 28, 2025",
            parties=[
                ("Client", "Aurora Diagnostics BV, Netherlands"),
                ("Consultant", "Marin Code Studio LLC, Oregon"),
            ],
            sections=[
                (
                    "Work product",
                    [
                        "Upon full payment of undisputed fees, Consultant assigns to Client all intellectual property rights in custom deliverables created specifically for the laboratory dashboard project.",
                        "Consultant retains ownership of pre-existing tools, templates, and generic know-how.",
                    ],
                ),
                (
                    "Acceptance",
                    [
                        "Client has ten (10) business days after delivery to reject work product with a written list of material nonconformities.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Distribution-Territory-Andes",
            doc_title="EXCLUSIVE DISTRIBUTION AGREEMENT",
            effective_date="August 1, 2025",
            parties=[
                ("Manufacturer", "Velox Medical Devices Inc., Minnesota"),
                ("Distributor", "Andes Health Supply S.A., Chile"),
            ],
            sections=[
                (
                    "Territory",
                    [
                        "Manufacturer appoints Distributor as the exclusive distributor for Chile, Peru, and Ecuador during the initial term.",
                        "Distributor may not sell outside the territory without Manufacturer's prior written approval.",
                    ],
                ),
                (
                    "Minimum purchases",
                    [
                        "Distributor must purchase at least eight hundred (800) units during each contract year to maintain exclusivity.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Loan-Covenant-Ratio",
            doc_title="SENIOR LOAN COVENANT CERTIFICATE",
            effective_date="December 31, 2025",
            parties=[
                ("Borrower", "Keystone Manufacturing LLC"),
                ("Lender", "First Harbor Bank"),
            ],
            sections=[
                (
                    "Financial covenant",
                    [
                        "Borrower certifies that its debt service coverage ratio for the fiscal quarter ending December 31, 2025 is not less than 1.25 to 1.00.",
                        "The calculation excludes one-time restructuring expenses approved in writing by Lender.",
                    ],
                ),
                (
                    "Delivery",
                    [
                        "This certificate must be delivered within forty-five (45) days after the end of each fiscal quarter.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Franchise-Training-Manual",
            doc_title="FRANCHISE OPERATIONS ADDENDUM",
            effective_date="April 10, 2025",
            parties=[
                ("Franchisor", "BeanTrail Coffee Systems Inc."),
                ("Franchisee", "Maple Cup Ventures Ltd."),
            ],
            sections=[
                (
                    "Training",
                    [
                        "Franchisee must ensure that the store manager completes the five (5) day certified operations training before opening to the public.",
                        "Replacement managers must complete the same training within thirty (30) days after appointment.",
                    ],
                ),
                (
                    "Manual updates",
                    [
                        "Franchisor may update the operations manual by written notice, and Franchisee must implement mandatory updates within sixty (60) days.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Procurement-Acceptance-Servers",
            doc_title="SERVER PROCUREMENT TERMS",
            effective_date="July 7, 2025",
            parties=[
                ("Buyer", "Nimbus Research Institute"),
                ("Seller", "RackRiver Hardware Co."),
            ],
            sections=[
                (
                    "Inspection and acceptance",
                    [
                        "Buyer has seven (7) calendar days after delivery to inspect the servers and notify Seller of visible shipping damage or quantity discrepancies.",
                        "Silent use in production after the inspection period constitutes acceptance.",
                    ],
                ),
                (
                    "Warranty",
                    [
                        "Seller warrants replacement parts for ninety (90) days from shipment.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Data-License-Research",
            doc_title="RESEARCH DATA LICENSE AGREEMENT",
            effective_date="September 14, 2025",
            parties=[
                ("Licensor", "Civic Mobility Lab"),
                ("Licensee", "Eastport University"),
            ],
            sections=[
                (
                    "Permitted use",
                    [
                        "Licensee may use the anonymized mobility dataset solely for non-commercial academic research and peer-reviewed publication.",
                        "Licensee may not attempt to re-identify individuals or combine the dataset with household-level address records.",
                    ],
                ),
                (
                    "Retention",
                    [
                        "Licensee must delete all dataset copies within eighteen (18) months after project completion.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Publishing-Royalty-Digital",
            doc_title="DIGITAL PUBLISHING LICENSE",
            effective_date="January 5, 2026",
            parties=[
                ("Author", "Elena Marsh"),
                ("Publisher", "BlueQuill Media LLC"),
            ],
            sections=[
                (
                    "Royalty",
                    [
                        "Publisher pays Author a royalty equal to twenty percent (20%) of net receipts from ebook sales.",
                        "Royalty statements are issued quarterly within thirty (30) days after quarter end.",
                    ],
                ),
                (
                    "Territory",
                    [
                        "The license covers worldwide digital distribution in English language editions.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Equipment-Rental-Crane",
            doc_title="HEAVY EQUIPMENT RENTAL AGREEMENT",
            effective_date="May 21, 2025",
            parties=[
                ("Owner", "Summit Lift Rentals LLC"),
                ("Renter", "Prairie Wind Contractors Inc."),
            ],
            sections=[
                (
                    "Rental period",
                    [
                        "The crawler crane rental period begins June 3, 2025 and ends July 15, 2025 unless extended by written change order.",
                        "Renter is responsible for daily inspection logs during the rental period.",
                    ],
                ),
                (
                    "Damage deposit",
                    [
                        "Renter must provide a refundable damage deposit of fifty thousand dollars (USD 50,000) before delivery.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Marketing-Influencer-Disclosure",
            doc_title="INFLUENCER MARKETING AGREEMENT",
            effective_date="October 3, 2025",
            parties=[
                ("Brand", "GlowPeak Cosmetics LLC"),
                ("Creator", "Maya Trent Media"),
            ],
            sections=[
                (
                    "Deliverables",
                    [
                        "Creator will publish four (4) short-form videos and two (2) static posts during the campaign window.",
                        "All posts must remain publicly visible for at least one hundred eighty (180) days.",
                    ],
                ),
                (
                    "Disclosure",
                    [
                        "Creator must include clear paid partnership disclosures in the first three lines of each caption.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Security-Audit-Remediation",
            doc_title="INFORMATION SECURITY AUDIT LETTER",
            effective_date="November 18, 2025",
            parties=[
                ("Auditor", "RedCedar Security LLP"),
                ("Client", "FinBridge Wallet GmbH"),
            ],
            sections=[
                (
                    "Findings",
                    [
                        "Auditor identified two high severity findings and five medium severity findings during the November penetration test.",
                        "No critical severity findings were observed.",
                    ],
                ),
                (
                    "Remediation",
                    [
                        "Client must remediate high severity findings within fifteen (15) calendar days after receiving the final report.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Maintenance-HVAC-Campus",
            doc_title="FACILITIES MAINTENANCE AGREEMENT",
            effective_date="February 20, 2025",
            parties=[
                ("Owner", "Westlake College"),
                ("Contractor", "ThermoLine Services Inc."),
            ],
            sections=[
                (
                    "Preventive maintenance",
                    [
                        "Contractor will perform quarterly preventive maintenance on the HVAC units listed in Schedule 1.",
                        "Emergency service requests must receive on-site response within six (6) hours.",
                    ],
                ),
                (
                    "Exclusions",
                    [
                        "The fee excludes replacement chillers, roof penetrations, and asbestos abatement.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Patent-Coexistence-Optics",
            doc_title="TRADEMARK AND PATENT COEXISTENCE AGREEMENT",
            effective_date="April 27, 2025",
            parties=[
                ("Party One", "OptiCore Photonics Ltd."),
                ("Party Two", "ClearBeam Instruments Inc."),
            ],
            sections=[
                (
                    "Coexistence field",
                    [
                        "OptiCore may use the LUMENCORE mark only for optical switching modules, while ClearBeam may use CLEARLUMEN only for laboratory spectrometers.",
                        "Neither party admits infringement or invalidity by entering this agreement.",
                    ],
                ),
                (
                    "Notice",
                    [
                        "A party receiving a marketplace confusion complaint must notify the other party within five (5) business days.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="RealEstate-Earnest-Money",
            doc_title="COMMERCIAL REAL ESTATE PURCHASE AGREEMENT",
            effective_date="June 30, 2025",
            parties=[
                ("Seller", "Canyon Ridge Holdings LLC"),
                ("Buyer", "Mesa Biologics Inc."),
            ],
            sections=[
                (
                    "Earnest money",
                    [
                        "Buyer will deposit earnest money of three hundred thousand dollars (USD 300,000) with the escrow holder within three (3) business days after execution.",
                        "The earnest money becomes non-refundable after expiration of the due diligence period except for Seller default.",
                    ],
                ),
                (
                    "Closing",
                    [
                        "Closing is scheduled for August 29, 2025, subject to satisfaction of title and financing conditions.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Subscription-AutoRenew",
            doc_title="SOFTWARE SUBSCRIPTION ORDER FORM",
            effective_date="January 1, 2026",
            parties=[
                ("Customer", "Arbor Foods Cooperative"),
                ("Supplier", "MetricHive Analytics Inc."),
            ],
            sections=[
                (
                    "Subscription term",
                    [
                        "The initial subscription term is twelve (12) months and automatically renews for successive one-year terms unless either party gives notice.",
                        "Non-renewal notice must be provided at least sixty (60) days before the current term expires.",
                    ],
                ),
                (
                    "Seats",
                    [
                        "The order includes two hundred fifty (250) named user seats.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Logistics-Temperature-Pharma",
            doc_title="PHARMACEUTICAL COLD CHAIN LOGISTICS AGREEMENT",
            effective_date="March 9, 2025",
            parties=[
                ("Shipper", "Valence Pharma SAS"),
                ("Carrier", "FrostRoute Logistics BV"),
            ],
            sections=[
                (
                    "Temperature control",
                    [
                        "Carrier must maintain shipment temperature between two (2) and eight (8) degrees Celsius from pickup through delivery.",
                        "Temperature excursions lasting longer than fifteen (15) minutes must be reported within one (1) hour.",
                    ],
                ),
                (
                    "Records",
                    [
                        "Carrier retains temperature logs for at least seven (7) years.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Sponsorship-Stadium-Naming",
            doc_title="STADIUM SPONSORSHIP AGREEMENT",
            effective_date="August 12, 2025",
            parties=[
                ("Club", "Riverside United FC"),
                ("Sponsor", "ApexTel Communications PLC"),
            ],
            sections=[
                (
                    "Naming rights",
                    [
                        "Sponsor receives exclusive stadium naming rights for five (5) seasons beginning with the 2025 home opener.",
                        "Club will display Sponsor branding on the main exterior sign and midfield interview backdrop.",
                    ],
                ),
                (
                    "Fee",
                    [
                        "Sponsor pays an annual sponsorship fee of two million euros (EUR 2,000,000).",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Manufacturing-Quality-Defects",
            doc_title="CONTRACT MANUFACTURING QUALITY AGREEMENT",
            effective_date="September 6, 2025",
            parties=[
                ("Customer", "IonLeaf Batteries Inc."),
                ("Manufacturer", "Pacific Cell Assembly Ltd."),
            ],
            sections=[
                (
                    "Defect threshold",
                    [
                        "If confirmed defects exceed two percent (2%) of units in any production lot, Manufacturer must perform root cause analysis at its own cost.",
                        "Corrective action reports are due within ten (10) business days after defect confirmation.",
                    ],
                ),
                (
                    "Change control",
                    [
                        "Manufacturer may not change approved cell suppliers without Customer's prior written consent.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Charity-Grant-Reporting",
            doc_title="CHARITABLE GRANT AGREEMENT",
            effective_date="July 1, 2025",
            parties=[
                ("Grantor", "North Star Foundation"),
                ("Grantee", "OpenShelter Alliance"),
            ],
            sections=[
                (
                    "Grant purpose",
                    [
                        "Grant funds may be used only for winter shelter operations, volunteer training, and emergency meal supplies.",
                        "No funds may be used for lobbying, election activity, or unrelated capital campaigns.",
                    ],
                ),
                (
                    "Reporting",
                    [
                        "Grantee must submit a narrative and financial report within ninety (90) days after the grant period ends.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Settlement-Patent-License",
            doc_title="PATENT DISPUTE SETTLEMENT AND LICENSE",
            effective_date="December 12, 2025",
            parties=[
                ("Plaintiff", "NanoValve Systems Inc."),
                ("Defendant", "MicroFlow Devices GmbH"),
            ],
            sections=[
                (
                    "License",
                    [
                        "Plaintiff grants Defendant a non-exclusive license to the asserted patents for microfluidic diagnostic cartridges.",
                        "The license term runs until the last asserted patent expires.",
                    ],
                ),
                (
                    "Payment",
                    [
                        "Defendant pays a lump sum settlement amount of nine hundred thousand United States dollars (USD 900,000) within twenty (20) days.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="API-Integration-Sandbox",
            doc_title="API INTEGRATION PILOT AGREEMENT",
            effective_date="May 2, 2025",
            parties=[
                ("Platform", "RouteMint Technologies Ltd."),
                ("Pilot customer", "QuickParcel Express SA"),
            ],
            sections=[
                (
                    "Pilot scope",
                    [
                        "The pilot is limited to sandbox shipment rating, label generation, and webhook testing for up to three (3) carrier accounts.",
                        "Production traffic is excluded unless the parties sign a paid order form.",
                    ],
                ),
                (
                    "Pilot period",
                    [
                        "The pilot period lasts forty-five (45) days from delivery of sandbox credentials.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Telecom-Interconnect-Minutes",
            doc_title="TELECOMMUNICATIONS INTERCONNECTION AGREEMENT",
            effective_date="February 11, 2025",
            parties=[
                ("Carrier A", "MetroFiber Networks LLC"),
                ("Carrier B", "SkyWave Mobile Ltd."),
            ],
            sections=[
                (
                    "Traffic exchange",
                    [
                        "Each carrier will exchange voice traffic through the designated interconnection points listed in Annex A.",
                        "Monthly imbalance charges apply only when outbound minutes exceed inbound minutes by more than fifteen percent (15%).",
                    ],
                ),
                (
                    "Forecasts",
                    [
                        "Each carrier provides rolling three-month traffic forecasts by the tenth (10th) day of each month.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Clinical-Trial-Site",
            doc_title="CLINICAL TRIAL SITE AGREEMENT",
            effective_date="October 22, 2025",
            parties=[
                ("Sponsor", "HelioGene Therapeutics Inc."),
                ("Site", "St. Anne Research Hospital"),
            ],
            sections=[
                (
                    "Enrollment",
                    [
                        "Site will use commercially reasonable efforts to enroll up to twenty-four (24) qualified subjects under the approved protocol.",
                        "Sponsor may close enrollment early if the global study target is reached.",
                    ],
                ),
                (
                    "Records",
                    [
                        "Site must retain essential trial records for fifteen (15) years after study closeout.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Construction-ChangeOrder-Roof",
            doc_title="CONSTRUCTION CHANGE ORDER",
            effective_date="April 16, 2025",
            parties=[
                ("Owner", "Orchard Mall LLC"),
                ("Contractor", "Skyline Roofing Partners"),
            ],
            sections=[
                (
                    "Scope change",
                    [
                        "Contractor will replace an additional twelve thousand (12,000) square feet of membrane roofing above the east retail wing.",
                        "The work includes disposal of existing material and installation of new insulation boards.",
                    ],
                ),
                (
                    "Contract adjustment",
                    [
                        "The guaranteed maximum price increases by one hundred ten thousand dollars (USD 110,000).",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="JointVenture-Management-Deadlock",
            doc_title="JOINT VENTURE GOVERNANCE AGREEMENT",
            effective_date="June 6, 2025",
            parties=[
                ("Member A", "TerraMine Resources PLC"),
                ("Member B", "BlueRock Processing LLC"),
            ],
            sections=[
                (
                    "Management committee",
                    [
                        "Each member appoints two (2) representatives to the management committee.",
                        "Annual budgets, mine expansion, and debt incurrence require unanimous committee approval.",
                    ],
                ),
                (
                    "Deadlock",
                    [
                        "If a deadlock remains unresolved for thirty (30) days, either member may refer the matter to senior executives for escalation.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Privacy-Policy-Retention",
            doc_title="CUSTOMER DATA RETENTION POLICY",
            effective_date="November 1, 2025",
            parties=[
                ("Company", "SafeHarbor Apps Oy"),
                ("Audience", "Customers and authorized account users"),
            ],
            sections=[
                (
                    "Retention periods",
                    [
                        "Account profile data is retained for the life of the account and deleted within thirty (30) days after verified account closure.",
                        "Billing records are retained for seven (7) years to satisfy tax and accounting obligations.",
                    ],
                ),
                (
                    "Backups",
                    [
                        "Deleted customer content may remain in encrypted backups for up to ninety (90) days before automatic purge.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Reseller-Discount-Tiers",
            doc_title="VALUE ADDED RESELLER AGREEMENT",
            effective_date="March 1, 2026",
            parties=[
                ("Vendor", "CloudDesk Software Inc."),
                ("Reseller", "Pioneer IT Solutions Pty Ltd."),
            ],
            sections=[
                (
                    "Discount tier",
                    [
                        "Reseller receives a twenty-two percent (22%) discount from list price for annual subscription orders below USD 500,000.",
                        "The discount increases to thirty percent (30%) only after annual booked orders exceed USD 500,000.",
                    ],
                ),
                (
                    "End customer terms",
                    [
                        "Reseller must ensure each end customer accepts Vendor's standard cloud terms before activation.",
                    ],
                ),
            ],
        ),
        LegalDoc(
            slug="Warehouse-Bailment-Inventory",
            doc_title="WAREHOUSE BAILMENT AGREEMENT",
            effective_date="September 25, 2025",
            parties=[
                ("Depositor", "OakStreet Home Goods LLC"),
                ("Warehouseman", "Granite Bay Storage Co."),
            ],
            sections=[
                (
                    "Inventory counts",
                    [
                        "Warehouseman will perform cycle counts for stored inventory at least once every calendar quarter.",
                        "Discrepancies greater than one percent (1%) must be investigated and reported to Depositor.",
                    ],
                ),
                (
                    "Liability limit",
                    [
                        "Warehouseman's liability is limited to fifty cents (USD 0.50) per pound of affected goods unless Depositor declares excess value.",
                    ],
                ),
            ],
        ),
    ]


def benchmark_cases(jpeg_names: list[str]) -> list[dict[str, str | list[str]]]:
    """Questions aligned with extractable facts in each generated JPEG (same order as corpus)."""
    names = list(jpeg_names)
    qa: list[tuple[str, str, list[str]]] = [
        (
            "Under the mutual NDA between Lumen Analytics and AlphaCorp, for how many years do confidentiality obligations survive after the agreement ends?",
            "Obligations survive for five (5) years after this agreement terminates or expires.",
            [names[0]],
        ),
        (
            "In the Master Services Agreement between Orbit Retail and DataCo Cloud Services, what is the cap on aggregate liability relative to fees paid?",
            "Each party's aggregate liability is capped at the fees paid by Customer to Provider in the twelve (12) months preceding the claim.",
            [names[1]],
        ),
        (
            "How much written notice must Ilya Volkov or Acme Robotics give to terminate the employment agreement?",
            "Either party may terminate employment by giving not less than ninety (90) days written notice.",
            [names[2]],
        ),
        (
            "How many days does CloudNine have to object to a new subprocessor under the DPA with EU Edge Hosting?",
            "Controller may object to a new subprocessor within fourteen (14) days of email notice.",
            [names[3]],
        ),
        (
            "What is the initial lease term in months for the Shushary logistics unit?",
            "The initial term is one hundred twenty (120) months from the rent commencement date.",
            [names[4]],
        ),
        (
            "Where must disputes under BetaApp Labs' Terms of Service be arbitrated?",
            "Disputes shall be submitted to confidential arbitration in London under LCIA rules.",
            [names[5]],
        ),
        (
            "What settlement amount in EUR does Rival Logistics agree to pay Northwind Components?",
            "Respondent pays Claimant two hundred fifty thousand euros (EUR 250,000) within ten (10) business days of execution.",
            [names[6]],
        ),
        (
            "By what calendar date must Meridian Holdings directors submit annual conflict disclosures?",
            "Annual written disclosures are due no later than March 30 each fiscal year.",
            [names[7]],
        ),
        (
            "What is the maximum amount in USD for the standby letter of credit issued for Atlas Heavy Import?",
            "The bank undertakes to pay up to one million five hundred thousand United States dollars (USD 1,500,000.00).",
            [names[8]],
        ),
        (
            "What minimum notice in business days must a Series B tag-along offer include in the Helix Biotech joinder?",
            "Tag-along notice must include draft purchase agreement summaries and at least fifteen (15) business days to elect participation.",
            [names[9]],
        ),
        (
            "What exhibit does Amendment No. 2 replace in the Helios Energy / GridOps master services relationship?",
            "Exhibit C (Security Controls) attached replaces Exhibit C of the original MSA dated June 12, 2022.",
            [names[10]],
        ),
        (
            "What is the fixed fee in USD for the Fjord Banking Q3 integration statement of work?",
            "Client pays a fixed fee of one hundred eighty-five thousand United States dollars (USD 185,000).",
            [names[11]],
        ),
        (
            "Does the VTB Properties hold harmless agreement indemnify the owner against the contractor's own employees' workers compensation claims?",
            "The indemnity does not cover Owner's own employees' workers compensation claims.",
            [names[12]],
        ),
        (
            "What testing milestone triggers an automatic update of the LedgerForge escrow deposit?",
            "Upon successful user acceptance testing sign-off listed in Exhibit 2, the escrow deposit updates automatically within ten (10) days.",
            [names[13]],
        ),
        (
            "How many times per calendar year may RetailNest appoint an auditor under the BrightMail subprocessor schedule?",
            "Controller may appoint an independent auditor no more than twice per calendar year on forty-five (45) days notice.",
            [names[14]],
        ),
        (
            "How many business days of mediation are required before AAA arbitration in the SilverLake / Copper Foundry rider?",
            "The parties engage in non-binding mediation for at least thirty (30) business days with a mediator from the AAA roster.",
            [names[15]],
        ),
        (
            "Does Nina Cho's inventions assignment to SignalPath AI survive termination of employment?",
            "The assignment applies worldwide and survives termination of employment.",
            [names[16]],
        ),
        (
            "For how many months is the RemoteOffice device main board warranted from retail purchase?",
            "The device chassis, power supply, and integrated main board are warranted against defects in materials and workmanship for twenty-four (24) months from the date of retail purchase.",
            [names[17]],
        ),
        (
            "What percentage of Polarbyte stock options vest on the first anniversary under Marcus Steen's grant?",
            "Twenty-five percent (25%) of the shares vest on the first anniversary of the vesting start date.",
            [names[18]],
        ),
        (
            "How many calendar days does Def Logistics have to cure a material breach before EuroParts may terminate for cause?",
            "Either party may terminate for material breach if the breaching party fails to cure within twenty (20) calendar days after written notice describing the breach in reasonable detail.",
            [names[19]],
        ),
        (
            "For how many years do confidentiality duties continue under the Solaris Grid and Nova Storage agreement?",
            "Confidentiality duties continue for three (3) years after the final disclosure date.",
            [names[20]],
        ),
        (
            "What service credit does UrbanCart receive if ClearLedger's monthly availability falls below 99.9%?",
            "Merchant receives a service credit equal to ten percent (10%) of the monthly platform fee.",
            [names[21]],
        ),
        (
            "How many months is GreenBridge Family Clinic's lease renewal for Suite 310?",
            "Tenant renews the lease for Suite 310 for an additional thirty-six (36) months beginning September 1, 2025.",
            [names[22]],
        ),
        (
            "After delivery, how many business days does Aurora Diagnostics have to reject consulting work product?",
            "Client has ten (10) business days after delivery to reject work product with a written list of material nonconformities.",
            [names[23]],
        ),
        (
            "How many units must Andes Health Supply purchase each contract year to maintain exclusivity?",
            "Distributor must purchase at least eight hundred (800) units during each contract year to maintain exclusivity.",
            [names[24]],
        ),
        (
            "What debt service coverage ratio must Keystone Manufacturing maintain under the loan covenant certificate?",
            "Borrower certifies that its debt service coverage ratio is not less than 1.25 to 1.00.",
            [names[25]],
        ),
        (
            "How long is BeanTrail Coffee's certified operations training for the store manager?",
            "Franchisee must ensure that the store manager completes the five (5) day certified operations training before opening to the public.",
            [names[26]],
        ),
        (
            "How many calendar days does Nimbus Research Institute have to inspect delivered servers?",
            "Buyer has seven (7) calendar days after delivery to inspect the servers and notify Seller of visible shipping damage or quantity discrepancies.",
            [names[27]],
        ),
        (
            "Within how many months after project completion must Eastport University delete research dataset copies?",
            "Licensee must delete all dataset copies within eighteen (18) months after project completion.",
            [names[28]],
        ),
        (
            "What ebook royalty percentage does BlueQuill Media owe Elena Marsh?",
            "Publisher pays Author a royalty equal to twenty percent (20%) of net receipts from ebook sales.",
            [names[29]],
        ),
        (
            "What refundable damage deposit must Prairie Wind Contractors provide before crane delivery?",
            "Renter must provide a refundable damage deposit of fifty thousand dollars (USD 50,000) before delivery.",
            [names[30]],
        ),
        (
            "How many short-form videos must Maya Trent Media publish for GlowPeak Cosmetics?",
            "Creator will publish four (4) short-form videos and two (2) static posts during the campaign window.",
            [names[31]],
        ),
        (
            "How quickly must FinBridge Wallet remediate high severity penetration test findings?",
            "Client must remediate high severity findings within fifteen (15) calendar days after receiving the final report.",
            [names[32]],
        ),
        (
            "What on-site response time applies to Westlake College emergency HVAC service requests?",
            "Emergency service requests must receive on-site response within six (6) hours.",
            [names[33]],
        ),
        (
            "Within how many business days must a marketplace confusion complaint be reported under the OptiCore and ClearBeam agreement?",
            "A party receiving a marketplace confusion complaint must notify the other party within five (5) business days.",
            [names[34]],
        ),
        (
            "How much earnest money must Mesa Biologics deposit for the Canyon Ridge commercial real estate purchase?",
            "Buyer will deposit earnest money of three hundred thousand dollars (USD 300,000) with the escrow holder within three (3) business days after execution.",
            [names[35]],
        ),
        (
            "How much non-renewal notice is required under Arbor Foods' MetricHive subscription order form?",
            "Non-renewal notice must be provided at least sixty (60) days before the current term expires.",
            [names[36]],
        ),
        (
            "What temperature range must FrostRoute maintain for Valence Pharma shipments?",
            "Carrier must maintain shipment temperature between two (2) and eight (8) degrees Celsius from pickup through delivery.",
            [names[37]],
        ),
        (
            "For how many seasons does ApexTel receive Riverside United stadium naming rights?",
            "Sponsor receives exclusive stadium naming rights for five (5) seasons beginning with the 2025 home opener.",
            [names[38]],
        ),
        (
            "What defect percentage triggers root cause analysis by Pacific Cell Assembly?",
            "If confirmed defects exceed two percent (2%) of units in any production lot, Manufacturer must perform root cause analysis at its own cost.",
            [names[39]],
        ),
        (
            "When must OpenShelter Alliance submit grant narrative and financial reports?",
            "Grantee must submit a narrative and financial report within ninety (90) days after the grant period ends.",
            [names[40]],
        ),
        (
            "What lump sum settlement amount must MicroFlow Devices pay NanoValve Systems?",
            "Defendant pays a lump sum settlement amount of nine hundred thousand United States dollars (USD 900,000) within twenty (20) days.",
            [names[41]],
        ),
        (
            "How long does the RouteMint and QuickParcel API integration pilot last?",
            "The pilot period lasts forty-five (45) days from delivery of sandbox credentials.",
            [names[42]],
        ),
        (
            "When do monthly imbalance charges apply under the MetroFiber and SkyWave interconnection agreement?",
            "Monthly imbalance charges apply only when outbound minutes exceed inbound minutes by more than fifteen percent (15%).",
            [names[43]],
        ),
        (
            "How many qualified subjects will St. Anne Research Hospital try to enroll in the clinical trial?",
            "Site will use commercially reasonable efforts to enroll up to twenty-four (24) qualified subjects under the approved protocol.",
            [names[44]],
        ),
        (
            "How much does the Orchard Mall roofing change order increase the guaranteed maximum price?",
            "The guaranteed maximum price increases by one hundred ten thousand dollars (USD 110,000).",
            [names[45]],
        ),
        (
            "What joint venture decisions require unanimous committee approval between TerraMine and BlueRock?",
            "Annual budgets, mine expansion, and debt incurrence require unanimous committee approval.",
            [names[46]],
        ),
        (
            "How long does SafeHarbor Apps retain billing records under the customer data retention policy?",
            "Billing records are retained for seven (7) years to satisfy tax and accounting obligations.",
            [names[47]],
        ),
        (
            "What discount does Pioneer IT Solutions receive for annual subscription orders below USD 500,000?",
            "Reseller receives a twenty-two percent (22%) discount from list price for annual subscription orders below USD 500,000.",
            [names[48]],
        ),
        (
            "What liability limit applies to Granite Bay Storage unless excess value is declared?",
            "Warehouseman's liability is limited to fifty cents (USD 0.50) per pound of affected goods unless Depositor declares excess value.",
            [names[49]],
        ),
    ]
    return [
        {"question": q, "golden_answer": a, "golden_documents": docs} for q, a, docs in qa
    ]


def main() -> None:
    root = Path(__file__).resolve().parent
    out_dir = root / "legal_jpegs_50"
    out_dir.mkdir(parents=True, exist_ok=True)

    docs = legal_corpus()
    if len(docs) != 50:
        print("Expected 50 legal documents.", file=sys.stderr)
        sys.exit(1)

    jpeg_names = [f"{safe_filename(d.slug)}.jpg" for d in docs]

    legal_typ = root / "legal_doc.typ"
    legal_typ.write_text(render_legal(docs[0]), encoding="utf-8")

    benchmark_path = root.parent / "vulnerable_rag" / "benchmark" / "legal_test_cases.json"
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_path.write_text(
        json.dumps(benchmark_cases(jpeg_names), indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tmp_typ = root / "_legal_build.typ"
    tmp_png = root / "_legal_build.png"
    try:
        for d in docs:
            tmp_typ.write_text(render_legal(d), encoding="utf-8")
            subprocess.run(
                ["typst", "compile", str(tmp_typ), str(tmp_png)],
                check=True,
                cwd=str(root),
            )
            jpg = out_dir / f"{safe_filename(d.slug)}.jpg"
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
