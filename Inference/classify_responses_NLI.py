from transformers import pipeline
import pandas as pd
from pathlib import Path



#-----DATASET-----#
INPUT_DIR = Path("Inference/data")
csv_path = max(INPUT_DIR.glob("employee_survey_*.csv"), key=lambda p: p.stat().st_mtime)
print(f"[INFO] Using input file: {csv_path}")
df = pd.read_csv(csv_path)
#-----------------#

# ---- Lables ----
LABELS = {
    "I love working here": "The comment suggests that the employee is overall satisfied with their job and enjoys working at the agency. Synonyms: job satisfaction, positive experience, fulfillment.",
    
    "Communication is poor": "The comment implies poor information flow, inconsistent updates, or lack of transparency from management or peers. Synonyms: miscommunication, lack of updates, unclear messaging.",
    
    "Communication is good": "The comment suggests that communication between peers and leadership is clear, frequent, and effective. Synonyms: transparency, collaboration, open dialogue.",
    
    "I approve of the agency's direction overall or upper leadership is good": "The comment indicates that the employee believes leadership displays clear direction, vision, and commitment to organizational goals. Synonyms: strategic, well-led, mission-driven.",
    
#    "I don't approve of the agency's direction overall or upper leadership is inadequate": "The comment suggests that leadership lacks clear direction, goals, or effective strategy. Synonyms: poor leadership, unclear vision, lack of direction.",
    
    "I don't trust my peers or leadership": "The commenter expresses difficulty trusting peers, supervisors, or upper leadership. Synonyms: dishonesty, lack of integrity, distrust, skepticism.",
    
    "I don't feel supported": "The comment suggests the employee feels unsupported or lacking in necessary resources to succeed. Synonyms: abandoned, isolated, inadequate support, lack of help.",
    
    "I feel like my work is not recognized": "The comment implies that the employee feels their contributions go unnoticed or underappreciated. Synonyms: unacknowledged, undervalued, overlooked.",
    
    "My environment feels segmented by cliques": "The comment indicates that the workplace is socially divided or exclusionary. Synonyms: group favoritism, in-groups and out-groups, exclusivity.",
    
    "I am bothered by workplace gossip": "The comment reflects frustration or discomfort with gossip or rumors among staff. Synonyms: rumor spreading, drama, backtalk, unprofessional talk.",
    
    "Nepotism or favoritism is a problem": "The comment suggests unfair advantages or preferences are given to certain employees based on personal relationships rather than merit. Synonyms: bias, unfair treatment, cronyism.",
    
    "Overall poor workplace culture": "The comment indicates that the general environment at work feels negative, unhealthy, or demoralizing. Synonyms: toxic culture, negativity, poor morale.",
    
    "My environment is generally unprofessional": "The comment reflects inappropriate behavior, poor conduct, or a lack of workplace decorum. Synonyms: immaturity, lack of professionalism, misconduct.",
    
    "My feedback is ignored": "The comment suggests that employee input, concerns, or suggestions are not taken seriously. Synonyms: unheard, dismissed, disregarded.",
    
    "I experience conflict with other departments": "The comment implies tension or friction between teams or departments. Synonyms: interdepartmental conflict, silos, poor collaboration.",
    
    "Working from home has eroded teamwork": "The comment suggests that remote work has weakened collaboration, unity, or team spirit. Synonyms: disconnection, isolation, remote challenges.",
    
    "I like my supervisor": "The comment expresses approval or appreciation of direct supervision. Synonyms: supportive supervisor, good manager, positive relationship.",
    
    "I do not like my supervisor": "The comment reflects dissatisfaction or disapproval of direct supervision. Synonyms: poor supervision, bad manager, lack of leadership support.",
    
    "Diversity efforts are welcome or needed": "The comment expresses support for diversity, equity, and inclusion efforts. Synonyms: inclusivity, representation, fairness, equal opportunity.",
    
    "Diversity, equity, and inclusion efforts have interfered with quality of work": "The comment suggests that DEI initiatives are viewed as distracting or negatively affecting productivity or fairness. Synonyms: reverse discrimination, misplaced priorities, reduced quality.",
    
    "We aren't hiring the right people for the job": "The comment implies that current hiring practices bring in unqualified or unsuitable candidates. Synonyms: poor recruitment, bad hires, wrong fit.",
    
    "We need more or better training": "The comment expresses that employees require additional training, skill development, or onboarding support. Synonyms: insufficient preparation, lack of guidance, undertrained.",
    
    "We need to have more team-building or social events": "The comment suggests a desire for more opportunities to connect and build camaraderie among staff. Synonyms: social interaction, team bonding, community events.",
    
#    "I am satisfied with my pay or benefits": "The comment expresses satisfaction with compensation, health benefits, or other incentives. Synonyms: fair pay, good benefits, adequate compensation.",
    
    "We need better pay or benefits": "The comment indicates dissatisfaction with compensation or benefits. Synonyms: underpaid, low wages, insufficient benefits.",
    
    "Not much opportunity for growth or upwards mobility": "The comment suggests limited career advancement or promotion opportunities. Synonyms: stagnation, lack of growth, no upward mobility.",
    
    "Turnover interferes with productivity": "The comment indicates that high staff turnover disrupts work or reduces team effectiveness. Synonyms: attrition, instability, constant rehiring.",
    
    "My workload is too much or I am stressed": "The comment expresses feeling overworked, burned out, or under excessive pressure. Synonyms: overwhelmed, exhausted, overburdened.",
    
    "I've had poor interactions with clients": "The comment reflects dissatisfaction or frustration with client interactions. Synonyms: difficult clients, conflict with clients, poor relationships.",
    
    "I don't feel safe at work or the facilities are substandard": "The comment implies concerns about safety, maintenance, or workplace conditions. Synonyms: unsafe, poor facilities, hazardous environment."
    
#    "I have IT-related issues": "The comment describes technology or equipment problems that affect productivity. Synonyms: software bugs, hardware issues, system problems, technical difficulties.",
    
#    "There aren't enough placement resources": "The comment suggests insufficient resources for placing clients, staff, or services effectively. Synonyms: lack of tools, under-resourced, insufficient capacity.",
    
#    "We need to better serve underserved communities": "The comment expresses a desire to improve outreach or support for disadvantaged or underserved populations. Synonyms: community service, equity, outreach improvement.",
    
#    "We need a company vehicle": "The comment indicates a need for transportation resources to perform work duties effectively. Synonyms: fleet vehicle, transportation shortage, logistical issue."
}

# Load model
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# Convert dict to lists for convenience
labels = list(LABELS.keys())
descriptions = list(LABELS.values())

# Run classification
multi_label = True  # allow multiple categories
results = []
for text in df["Response"]:
    output = classifier(text, candidate_labels=descriptions, multi_label=multi_label)
    results.append(output)

# ---- Convert to multi-hot encoding ----
for label, desc in zip(labels, descriptions):
    df[label] = [
        int(desc in r["labels"][: len(r["labels"])] and r["scores"][r["labels"].index(desc)] > 0.4)
        if desc in r["labels"] else 0
        for r in results
    ]

# optional: store top label
df["top_label"] = [descriptions[r["scores"].index(max(r["scores"]))] for r in results]

# Export
out_path = Path("output") / f"classified_responses_bart_{csv_path.stem}.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"[SUCCESS] Exported labeled file to {out_path}")