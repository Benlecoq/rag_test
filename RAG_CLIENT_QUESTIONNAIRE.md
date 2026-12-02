# AI knowledge assistant — client discovery questionnaire

Company: ____________________  Contact / role: ____________________  Date: __________

## Before you start

This questionnaire helps us design an assistant that answers questions using your company's information. No technical AI knowledge is required. Estimates are welcome; write “unknown” where necessary. Answer for the information and users included in the proposed project, not necessarily the whole company. Select multiple options where relevant. Complete the main questionnaire first; complete only the follow-ups that apply. Do not send passwords, personal information or confidential documents through an unapproved channel.

For each requested capability, distinguish **essential at launch / useful later / not needed / unsure**. If a capability is rarely used but a failure would have serious consequences, flag it explicitly.

## 1. Business goals and scope

**1.1** What problem should the assistant solve? What do people do today instead (search folders, ask colleagues, read manuals, contact support)? How much time or money does this currently cost?

**1.2** Who will use it? (Internal staff / technicians / managers / customer support / customers / partners / other.) Which teams, locations and languages should be supported at launch? How experienced are users with the subject?

**1.3** What are the top three tasks it should perform? For each, describe how often it occurs, its value, and what happens if the answer is wrong. Examples: find a policy, troubleshoot a machine, summarize a contract, compare products.

**1.4** Should it only answer questions, or also draft documents, perform calculations, fill forms or take actions in other systems? Which actions require human approval? What must it never do?

**1.5** What would make the project successful? (Time saved, fewer support tickets, faster onboarding, fewer errors, other.) Give a measurable target if possible. What is explicitly out of scope for the first release?

## 2. Information sources and size

**2.1** Where does relevant information live? (Shared drives / SharePoint or other document platforms / websites / email / PDFs / Word / spreadsheets / databases or business software / other.) Who owns each source and can approve access? Should the assistant use only internal sources or also approved external information?

**2.2** Complete one row per main document collection. Rough estimates are fine. Split collections when their formats, permissions or importance differ.

| Collection / owner | Format and location | Approx. files / pages / GB | Typical and largest file length | Importance (essential / useful / optional) | Update frequency |
|---|---|---|---|---|---|
| | | | | | |
| | | | | | |
| | | | | | |

**2.3** How much information is in scope today? Under 100 files / 100–1,000 / 1,000–10,000 / over 10,000 / unknown. If known, estimate total pages and annual growth. Are there many duplicate files or multiple versions?

**2.4** How well organized is it? Mostly consistent headings and sections / mixed formats / long unstructured text / many scanned or handwritten pages. Can text be selected and copied? Are there broken files, poor scans or missing pages? Approximately what share is affected?

**2.5** Which languages are documents written in, and approximately in what proportions? Must users search in one language and receive answers from documents in another? Are there internal abbreviations or specialized vocabulary?

**2.6** Which source wins if documents disagree? Are old versions still useful, or should only current approved versions be used? Who decides whether a source is authoritative?

## 3. Photos, tables, diagrams and other visual information

**3.1** For each type below, estimate its prevalence and its importance separately. Count pages, not just files containing at least one visual. Use bands: none / under 5% / 5–20% / 21–50% / over 50% / unknown. Shares may overlap.

| Content type | % of relevant pages containing it | % of expected questions requiring it | Is the information also available in text? (all / some / none / unknown) | Priority at launch |
|---|---|---|---|---|
| Decorative photos, logos | | | | |
| Meaningful photos / product images | | | | |
| Tables / spreadsheets | | | | |
| Charts / graphs | | | | |
| Diagrams / schematics / flowcharts | | | | |
| Scanned pages / handwriting | | | | |
| Other (e.g. equations, audio/video) | | | | |

**3.2** For visuals that matter, what should the assistant do? Find the right page / display the image / explain the image / read precise values / compare images / follow connections in a diagram. Give one or two real example questions. How often do they occur? Can a caption, structured table or existing description answer them instead?

**3.3** If only a few important diagrams or photos exist, could they be handled separately (e.g. manually described or linked)? Would that be acceptable? What would be the consequence of missing or misreading one? Identify any rare but safety-critical visuals.

**3.4** Will users also upload their own images or scans when asking questions? How often, and for what purpose? (Skip if no.)

## 4. Questions people will ask

**4.1** Estimate the share of expected questions in each category (use the same percentage bands as section 3; categories can overlap). Mark each as essential at launch / useful later / not needed. Supply an example for important categories.

| Question type | Example | Expected share | Priority / consequence of a wrong answer |
|---|---|---|---|
| Find an exact fact or reference | What is error E405? | | |
| Ask in everyday language | Why does the machine stop suddenly? | | |
| Follow a detailed procedure | How do I complete this maintenance task? | | |
| Summarize an entire document | Summarize this contract | | |
| Compare several documents | How do these two policies differ? | | |
| Connect several facts or relationships | Which products use a part affected by this recall? | | |
| Identify themes across many documents | What are the most common incident causes? | | |
| Look up live values or calculate | What is today's stock level? | | |
| Interpret visual content | What does this wiring diagram show? | | |

**4.2** How often do questions contain exact product names, part numbers, error codes, legal references or IDs? Never / rarely / sometimes / often / almost always. Do small spelling differences matter? Give examples of identifiers and synonyms.

**4.3** Are answers usually found in one short passage, a full section, a whole document, or several documents? How often does a passage depend on a heading, previous section, pronoun or another document to make sense?

**4.4** Are relationships explicitly recorded in tables or business systems (e.g. part belongs to machine), or must they be inferred from documents? How frequently must the assistant follow several links to answer? Give a real example if important.

**4.5** How clear are typical questions? Mostly precise / sometimes vague / often vague or incomplete. Should the assistant ask a follow-up, try to find the answer another way, or immediately say it cannot answer? Are users likely to ask follow-up questions relying on previous messages?

**4.6** What proportion of questions are likely to repeat? Are they identical, phrased differently, or only superficially similar with important differences (different customer, machine, version or date)? Would reusing a recent answer be acceptable, and for how long?

## 5. Answer quality, format and risk

**5.1** What should an answer look like? Short answer / step-by-step / detailed explanation / table / summary / structured data for another system. Should the assistant use a particular tone or language?

**5.2** How important are sources? Optional / links for key claims / every important claim must have a clickable source, page or section / exact supporting quotations required. Should users be able to open the original document or image?

**5.3** What should happen if evidence is missing, outdated, contradictory or unclear? Ask a question / give a clearly qualified partial answer / say it cannot answer / refer to a human. Is information outside your documents allowed, and under what conditions?

**5.4** Classify the consequences of errors by task: minor inconvenience / lost time or money / serious operational, legal, financial or safety consequences. Which topics need mandatory human verification or should be excluded entirely? Are there differences between internal and customer-facing answers?

**5.5** Would you accept a slower answer for better accuracy? For which tasks? Who will review sample answers and decide whether they are acceptable before launch?

## 6. Freshness and content management

**6.1** How often is information added, changed or deleted? Rarely / monthly / weekly / daily / continuously. Approximately how many files or records change in a typical week? Are changes usually small edits or full replacements?

**6.2** After an update, how soon must answers reflect it? Immediately / within minutes / within hours / next day / weekly acceptable. Does this differ by collection or task?

**6.3** Must deleted or restricted information become inaccessible immediately? Who changes permissions and how are those changes communicated? Must historical versions remain searchable by authorized users?

**6.4** Who will manage documents after launch? Should new documents be approved before becoming searchable? Is there an existing automated way to detect changes?

## 7. Privacy, security and access

**7.1** What kinds of information are involved? Public / internal / confidential business information / personal data / highly restricted data. Which collections have which classification? Are there applicable contractual, regulatory or internal security requirements?

**7.2** Who may see which information? Everyone in scope / department-specific / project-specific / customer-specific / individual permissions. Are there multiple separate companies or customers? Should existing permissions be mirrored exactly? Give an example of a document one user may see but another must not.

**7.3** Is it acceptable for document contents, questions or answers to be processed by an approved external AI service? For each category, specify allowed / prohibited / needs approval. Are cloud databases, backups, logs, monitoring and support access subject to the same rules? Any required country or region for storage and processing?

**7.4** Is fully on-site operation or operation without internet mandatory, preferred, or unnecessary? What existing servers, GPUs or cloud services are available? Who approves providers and data flows?

**7.5** Can logs contain questions, answers or document excerpts? Or only technical information such as timing and errors? May usage be tracked by user or team? Specify retention, deletion, audit and export requirements, and who can access logs.

**7.6** How should users sign in? Existing company login / individual accounts / customer portal / other. Any requirements for encryption, audit records, redaction of personal information, or security testing? Who signs off?

## 8. Traffic, response time and availability

**8.1** Estimate users at launch and in 12 months: registered users, active users per day, questions per active user per day, and maximum simultaneous users. If unknown, give low / expected / peak scenarios. Are there predictable busy periods?

**8.2** What response time feels acceptable for normal questions? Under 2 seconds / 2–5 / 5–15 / 15–30 / over 30 seconds. What is the maximum acceptable wait for a complex question? Is showing the answer as it is generated helpful? Can longer tasks run as batch jobs?

**8.3** When must the service be available? Business hours / 24/7 / other. If it stops working, how long can the business tolerate an outage? How much recently added data could be lost and restored from source? Is a manual workaround available?

**8.4** If traffic spikes or a service fails, which is preferable: wait, receive a simpler but still grounded answer, switch to another approved service, or contact a human? Are per-user usage limits acceptable?

## 9. Budget, hosting and maintenance

**9.1** What budget is available for initial setup, and separately for monthly operation? Give ranges and currency. Is there a hard monthly spending limit? Should infrastructure, support and AI usage all fit within it?

**9.2** Rank your priorities (1 = most important): answer quality, data privacy, speed, low monthly cost, low setup cost, availability, ease of maintenance. Which are non-negotiable, and which can be traded off?

**9.3** Do you prefer predictable fixed infrastructure costs, usage-based costs, or whichever provides the best total value? Are there existing provider contracts, approved vendors, or hosting restrictions?

**9.4** Who will maintain the system (internal IT / external provider / shared)? Who can manage updates, backups, security and incidents? Do you have a test environment and a deployment approval process?

**9.5** How should the assistant be accessed? Web app / existing intranet / Teams or Slack / customer portal / API integration / other. Which integrations are essential at launch? Who can authorize access to them?

## 10. Examples and acceptance testing

**10.1** Provide 10–20 realistic questions for initial discovery (more during validation), representing frequent tasks, difficult questions and rare high-impact tasks. Include questions the assistant should refuse or cannot answer. Use approved sample data only.

| Real question | Expected answer or acceptable outcome | Trusted source / page | Frequency | Consequence of error | User role |
|---|---|---|---|---|---|
| | | | | | |
| | | | | | |
| | | | | | |

**10.2** Can you provide representative sample documents, including typical, difficult, visual, outdated and restricted examples, through an approved channel? Who can explain the documents and resolve ambiguities?

**10.3** What minimum quality, speed and cost targets must the pilot meet? Who approves the pilot and production launch? What feedback process should be available to users?

## 11. Optional follow-up with IT / security

Complete with the appropriate technical contact only where relevant.

- Source access: APIs, authentication, synchronization, change events, rate limits, permission mapping, stable document IDs and links.
- Existing infrastructure: approved hosting regions, CPU/RAM/GPU capacity, networking, private connectivity, storage, backup and recovery arrangements.
- Security: identity provider, access roles, separation of customers, encryption, key management, logging policies, vendor approval, deletion and incident response.
- Operational constraints: expected peak throughput, deployment environments, monitoring tools already used, alert recipients, maintenance windows and service targets.

## Closing

What have we not asked that would affect whether this assistant is useful, safe or acceptable to your organization?

Next step: confirm scope, inspect representative documents, agree on pilot questions and acceptance criteria, then propose an architecture and cost range.
