"""
generate_report.py
------------------
Generates the final project report (.docx) for the Model Monitoring Dashboard
following the Meerut Institute of Technology format, including the candidate's
information (Param Pratap Bhardwaj, Roll No: 2302920100099).
"""

import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOT_DIR = os.path.join(BASE_DIR, "screenshots")
OUT_PATH = os.path.join(BASE_DIR, "Model_Monitoring_Dashboard_Project_Report.docx")

# Candidate info (from user)
CANDIDATE_NAME = "Param Pratap Bhardwaj"
ROLL_NO = "2302920100099"
SUPERVISOR = "Ms. Pragya Rahguvanshi"
HOD = "Mr. MIH Ansari"
PROJECT_TITLE = "Model Monitoring Dashboard"
INSTITUTE = "MEERUT INSTITUTE OF TECHNOLOGY, MEERUT"
DEPT = "DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING"
UNIV = "DR. A.P.J. ABDUL KALAM TECHNICAL UNIVERSITY, UTTAR PRADESH, LUCKNOW"
DATE = "November, 2026"

doc = Document()

# ---------- Base styles ----------
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor(0, 0, 0)
pf = normal.paragraph_format
pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
pf.space_after = Pt(12)  # paragraph spacing ~2.0 relative

# Margins: Top 1.0, Bottom 1.0, Left 1.5, Right 1.0
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.5)
    section.right_margin = Inches(1.0)


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right),
                     ("left", left), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def para(text="", size=12, bold=False, align="justify", space_after=12,
         space_before=0, italic=False, font="Times New Roman", color=None,
         line=1.5):
    p = doc.add_paragraph()
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT, "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing = line
    if text:
        r = p.add_run(text)
        r.font.name = font
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = color if color else RGBColor(0, 0, 0)
    return p


def heading(text, size=16, align="center", space_before=18, space_after=12):
    return para(text, size=size, bold=True, align=align,
                space_before=space_before, space_after=space_after)


def add_figure(image_path, caption, width_inches=5.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(image_path, width=Inches(width_inches))
    # caption below figure
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(12)
    cap.paragraph_format.line_spacing = 1.0
    r = cap.add_run(caption)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = False


def page_break():
    doc.add_page_break()


# =====================================================================
# TITLE PAGE (no page number)
# =====================================================================
for _ in range(6):
    para("", space_after=12)

heading(PROJECT_TITLE, size=18, align="center", space_before=6, space_after=18)
para("A project report submitted in partial fulfillment of the requirements for the", size=12, align="center", space_after=6)
para("Award of degree of", size=12, align="center", space_after=6)
heading("Bachelor of Technology", size=14, align="center", space_after=6)
para("in", size=12, align="center", space_after=6)
heading("Computer Science & Engineering", size=14, align="center", space_after=18)

para("By", size=12, align="center", space_after=6)
para(f"{CANDIDATE_NAME} ({ROLL_NO})", size=12, align="center", space_after=6)
para("Under the supervision of", size=12, align="center", space_after=6)
para(f"{SUPERVISOR}", size=12, align="center", space_after=18)

for _ in range(4):
    para("", space_after=12)

para(DEPT, size=12, align="center", space_after=6)
para(INSTITUTE, size=12, align="center", space_after=6)
para("", size=12, align="center", space_after=6)
para("Affiliated to", size=12, align="center", space_after=6)
para(UNIV, size=12, align="center", space_after=6)
para(DATE, size=12, align="center", space_after=6)

page_break()

# =====================================================================
# CERTIFICATE
# =====================================================================
heading("CERTIFICATE", size=16, align="center", space_after=16)
para("I hereby declare that the work which is being presented in the project report entitled,", size=12, align="justify", space_after=6)
para(f"\u201c{PROJECT_TITLE}\u201d, in partial fulfillment of the requirements for the award of degree of", size=12, align="justify", space_after=6)
para("Bachelor of Technology submitted in Computer Science and Engineering of Meerut Institute of Technology, Meerut,", size=12, align="justify", space_after=6)
para("is an authentic record of my own work carried out under the supervision of " + SUPERVISOR + " and refers other researcher\u2019s works which are duly listed in the reference section.", size=12, align="justify", space_after=12)
para("The matter presented in this Project has not been submitted for the award of any other degree of this or any other university.", size=12, align="justify", space_after=18)

para(f"({CANDIDATE_NAME})", size=12, align="left", space_after=18)

para("This is to certify that the above statement made by the candidate is correct and true to the best of my knowledge.", size=12, align="justify", space_after=18)
para(f"({SUPERVISOR})", size=12, align="left", space_after=6)
para("Assistant Professor", size=12, align="left", space_after=6)
para("Meerut Institute of Technology, MEERUT.", size=12, align="left", space_after=18)

para("Countersigned by", size=12, align="left", space_after=12)
para(f"(Name of Project Coordinator)   ({HOD})", size=12, align="left", space_after=6)
para("HOD - CSE", size=12, align="left", space_after=6)
para("Meerut Institute of Technology, MEERUT.", size=12, align="left", space_after=6)

page_break()

# =====================================================================
# ACKNOWLEDGEMENT (roman ii)
# =====================================================================
heading("ACKNOWLEDGEMENT", size=16, align="center", space_after=16)
para("It gives us a great sense of pleasure to present the report of the B. Tech Project undertaken during B. Tech. Final Year.", size=12, align="justify", space_after=6)
para("We owe special debt of gratitude to Ms. Pragya Rahguvanshi and Mr. MIH Ansari, Department of Computer Science & Engineering, Meerut Institute of Technology, Meerut for his constant support and guidance throughout the course of our work.", size=12, align="justify", space_after=6)
para("His sincerity, thoroughness and perseverance have been a constant source of inspiration for us. It is only his cognizant efforts that our endeavors have seen light of the day.", size=12, align="justify", space_after=6)
para("We also take the opportunity to acknowledge the contribution of Mr. MIH Ansari, Head, Department of Computer Science & Engineering, Meerut Institute of Technology, Meerut for his full support and assistance during the development of our project.", size=12, align="justify", space_after=6)
para("We also do not like to miss the opportunity to acknowledge the contribution of all project co-coordinators and faculty members of the department for their kind assistance and cooperation during the development of our project. Last but not the least, we acknowledge our friends for their contribution in the completion of the project.", size=12, align="justify", space_after=18)

para("Signature:                                                  Signature:", size=12, align="left", space_after=6)
para(f"Name: {CANDIDATE_NAME}                                      Name:", size=12, align="left", space_after=6)
para(f"Roll No.: {ROLL_NO}                                  Roll No.:", size=12, align="left", space_after=6)
para("Date:                                                      Date:", size=12, align="left", space_after=18)

page_break()

# =====================================================================
# ABSTRACT (roman iii)
# =====================================================================
heading("ABSTRACT", size=16, align="center", space_after=12)
abstract_text = (
    "This project presents a Model Monitoring Dashboard developed using Python and Streamlit to "
    "observe machine learning model performance in production and detect data drift in real time. "
    "The dashboard compares reference (training) and current (production) datasets using statistical "
    "drift detection based on the Kolmogorov\u2013Smirnov test, tracks classification metrics such as "
    "accuracy, precision, recall and F1-score, displays prediction logs with confidence scores, and "
    "raises alerts for significant distribution shifts or performance degradation. A Random Forest "
    "classifier was trained on synthetic loan-approval data, and intentional distribution shifts were "
    "introduced in the production data to simulate real-world drift. The system provides visualizations "
    "including feature distribution comparisons, drift statistics, confusion matrix, and performance "
    "trends. The findings show that key features (age, income, credit score) drifted in production, "
    "causing a measurable decline in model accuracy, highlighting the importance of continuous monitoring "
    "and timely retraining. The dashboard enables stakeholders to detect issues early and take corrective "
    "action, improving model reliability in production environments."
)
para(abstract_text, size=12, align="justify", space_after=0)

page_break()

# =====================================================================
# TABLE OF CONTENTS
# =====================================================================
heading("TABLE OF CONTENTS", size=16, align="center", space_after=16)

toc_items = [
    ("CERTIFICATE", "i"),
    ("ACKNOWLEDGEMENT", "ii"),
    ("ABSTRACT", "iii"),
    ("LIST OF TABLES", "iv"),
    ("LIST OF FIGURES", "v"),
    ("LIST OF ABBREVIATIONS", "vi"),
    ("CHAPTER 1: INTRODUCTION", "1"),
    ("1.1 Background of the Study", "1"),
    ("1.2 Problem Statement", "2"),
    ("1.3 Objectives of the Study", "2"),
    ("1.4 Scope of the Project", "3"),
    ("1.5 Organization of the Report", "3"),
    ("CHAPTER 2: LITERATURE REVIEW", "4"),
    ("2.1 Review of Existing Work", "4"),
    ("2.2 Comparative Analysis", "5"),
    ("2.3 Gap Identification", "5"),
    ("CHAPTER 3: SYSTEM ANALYSIS & FEASIBILITY STUDY", "6"),
    ("3.1 Existing System", "6"),
    ("3.2 Proposed System", "7"),
    ("3.3 Feasibility Study", "8"),
    ("CHAPTER 4: SYSTEM DESIGN", "9"),
    ("4.1 Use Case Diagram", "9"),
    ("4.2 Data Flow Diagram (DFD)", "10"),
    ("4.3 Class Diagram", "11"),
    ("4.4 Activity Diagram", "12"),
    ("4.5 Database Design", "13"),
    ("CHAPTER 5: IMPLEMENTATION & RESULTS", "14"),
    ("5.1 Tools & Technologies Used", "14"),
    ("5.2 Implementation Details", "15"),
    ("5.3 Test Cases", "16"),
    ("5.4 Results (Snapshots with explanation)", "17"),
    ("5.6 Advanced Features", "21"),
    ("5.7 Discussion", "22"),
    ("CHAPTER 6: CONCLUSION AND FUTURE SCOPE", "23"),
    ("CHAPTER 7: ADVANCED FEATURES & DEPLOYMENT", "24"),
    ("7.1 System Architecture (Three-Tier with Advanced Modules)", "24"),
    ("7.2 Live Streaming Simulation", "24"),
    ("7.3 Concept Drift Detection", "25"),
    ("7.4 Automated Retraining Pipeline", "25"),
    ("7.5 A/B Model Testing", "25"),
    ("7.6 Cloud Deployment", "26"),
    ("REFERENCES", "26"),
    ("APPENDICES", "27"),
]
for item, page in toc_items:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"{item} ........................................................ {page}")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)

page_break()

print("Part 1 written: front matter (title, certificate, acknowledgement, abstract, TOC)")
print(f"Document has {len(doc.paragraphs)} paragraphs so far.")

# ---------- Wire in chapters ----------
import sys
sys.path.insert(0, BASE_DIR)
from src import report_chapters

report_chapters.build_chapters(doc)

doc.save(OUT_PATH)
print(f"\nReport saved to {OUT_PATH}")
