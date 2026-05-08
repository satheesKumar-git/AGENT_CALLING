# ALL 55 SCENARIOS V4 — BUILD SUMMARY
======================================================================

## WHAT CHANGED FROM V3 → V4

### 1. NEW FILES ADDED
- common_questions.yaml — Q1 (Representative name) + Q2 (Claim status)
- ending_questions.yaml — E1 (Claim number) + E2 (Reference number) + E3 (Notes)

### 2. REMOVED FROM ALL 55 SCENARIOS
- Q1 'Mode of claim verification' — DELETED (unwanted question)
- Q2 'Representative name' — MOVED to common_questions.yaml
- Q3 'Claim status' — MOVED to common_questions.yaml
- Last 3 ending questions — MOVED to ending_questions.yaml
- 'response_type' field — REMOVED from all questions
- 'display_hint' field — REMOVED from all questions
- Old 'ending_questions:' block — REMOVED

### 3. STRUCTURE CHANGES
- Added 'flow' field: linear | yes_no | branching
- linear → has 'next: QX'
- yes_no → has 'branches: {yes: QX, no: QY}' (both paths explicit)
- branching → has 'options: [...]' and 'branches: {opt1: QX, opt2: QY}'
- No more ambiguous 'next' on yes_no or branching questions
- Unified 'Reference Number' (removed 'Call Reference Number' variant)

### 4. CONDITION FIXES
- All Q references renumbered (old Q4→new Q1, etc.)
- Compound conditions removed from wrong question branches
- Flow instructions stripped from conditions (e.g. '→ If Yes → Q7')

### 5. QUESTION ORDER
- Follows Excel order exactly (Option A)
- No more reordering unconditional before conditional

======================================================================

## PER-SCENARIO SUMMARY
#    Scenario Name                                                   Old  New   L   Y   B
-------------------------------------------------------------------------------------
S1   Claim Paid                                                       35   29  26   0   3
S2   Claim In Process                                                 19   13  10   3   0
S3   Claim is Approved to Pay                                         16   10  10   0   0
S4   No Claim on File                                                 23   18  16   1   1
S5   Claim paid & applied towards offset                              25   19  19   0   0
S6   Claim paid to patient                                            15    9   9   0   0
S7   Claim applied towards Deductible                                 21   15  13   2   0
S8   Claim denied as the patient cannot be identified                 15    9   4   5   0
S9   Claim denied as Coverage Terminated                              15    9   5   4   0
S10  Claim denied as the time limit for filing has expired            22   16  10   5   1
S11  Claim denied as authorization absent or missing                  25   19  10   9   0
S12  Claim denied as referral is absent or missing                    21   15   9   5   1
S13  Claim denied as maximum benefit exhausted/reached                16   10   7   2   1
S14  Claim denied as non-covered charges                              19   13  11   1   1
S15  Claim denied as non-covered charges, as the provider is out of   14    8   6   2   0
S16  Claim denied as additional information was requested from the    17   11   9   2   0
S17  Claim denied as medical records were requested                   14    8   6   1   1
S18  Claim denied as Duplicate                                        15    9   7   1   1
S19  Claim denied as the patient enrolled in hospice                  14    8   4   2   2
S20  Claim denied as procedure code inconsistent with the modifier    20   14   9   5   0
S21  Claim denied for invalid modifier on date of service             19   13   8   4   1
S22  Claim denied as the diagnosis code is inconsistent with the pr   18   12   8   4   0
S23  Claim denied as the diagnosis code is invalid for the date of    20   14  11   3   0
S24  Claim denied as the Procedure code was invalid on the date of    19   13   9   4   0
S25  Claim denied as the referring provider is not eligible to refe   24   18   9   8   1
S26  Claim denied for primary EOB                                     17   11   7   3   1
S27  Claim denied as the other payer is primary                       15    9   7   2   0
S28  Claim paid directly to provider under Capitation contract/Clai   16   10   9   1   0
S29  Claim denied for invalid place of service                        16   10   8   1   1
S30  Claim denied as primary paid more than the secondary allowed a   13    7   5   2   0
S31  Claim denied as medically not necessity                          34   28  21   5   2
S32  Claim denied as this is a work-related injury/illness and thus   19   13   8   5   0
S33  Claim denied as this injury/illness is covered by the liabilit   20   14   8   6   0
S34  Claim denied as this injury/illness is the liability of the no   18   12   7   5   0
S35  Claim denied as Bundle/Inclusive                                 15    9   8   1   0
S36  Claim denied as globally inclusive to Surgery                    19   13   9   4   0
S37  Claim denied as the rendering provider is not eligible to perf   15    9   4   4   1
S38  Claim denied as the procedure code is inconsistent with the pr   15    9   4   4   1
S39  Claim denied as the procedure code is not paid separately        23   17  11   6   0
S40  Claim denied as routine services not covered                     21   15  11   4   0
S41  Claim denied as this provider was not certified/eligible to be   17   11   7   2   2
S42  Claim denied as pre-existing condition not covered               11    5   4   0   1
S43  Claim denied as the Procedure code is inconsistent with the pa   15    9   7   1   1
S44  Claim denied as the Procedure code is inconsistent with the pa   17   11  10   1   0
S45  Claim denied as the diagnosis code is inconsistent with the pa   16   10   8   0   2
S46  Claim denied as the diagnosis code is inconsistent with the pa   15    9   7   1   1
S47  Claim denied for invalid or missing NDC Code                     14    8   5   3   0
S48  Claim denied for invalid or missing CLIA Number                  17   11   7   4   0
S49  Claim denied for new patient/Established patient criteria not    14    8   6   2   0
S50  Claim denied as it is already paid to another provider           13    7   6   1   0
S51  Claim denied as CPT has reached the maximum allowance for a sp   13    7   6   0   1
S52  Claim denied as the date of death precedes the date of service   14    8   7   0   1
S53  Claim denied as Procedure/treatment/drug is deemed experimenta   15    9   6   3   0
S54  Claim denied as the Payer deems the information submitted does   20   14   9   3   2
S55  Claim denied as the Revenue code and Procedure code do not mat   14    8   5   3   0

L = linear | Y = yes_no | B = branching
Old = total questions in Excel | New = scenario-only questions (without common/ending)

## TOTAL FILES: 57
- 1 common_questions.yaml
- 1 ending_questions.yaml
- 55 scenario YAML files