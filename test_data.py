"""Shared test/demo data for claim, patient, and provider details.

Imported by ``agent_local.py``, ``test_chat.py``, and any other entrypoint
that needs demo data for a session.

Provider auth fields: facility_name, npi, tax_id, p10_number
Patient fields: name, dob, ssn, member_id, group_number, address, phone
Claim fields: date_of_service, billed_amount, payer
"""

TEST_CLAIM = {
    "date_of_service": "01/15/2024",
    "billed_amount": "$4,250.00",
    "payer": "Blue Cross Blue Shield",
}

TEST_PATIENT = {
    "name": "John Smith",
    "dob": "03/22/1985",
    "ssn": "XXX-XX-4532",
    "member_id": "XYZ123456789",
    "group_number": "GRP-5500",
    "address": "123 Main Street, Springfield, IL 62701",
    "phone": "(555) 123-4567",
}

TEST_PROVIDER = {
    "facility_name": "Annexmed Medical Center",
    "name": "Annexmed Medical Center",
    "npi": "1234567890",
    "tax_id": "12-3456789",
    "p10_number": "P10-AMC-0042",
}
