"""
report_chapters.py
------------------
Adds Chapters 1-6, References, and Appendices to the project report document.
"""

from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

SHOT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "screenshots")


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


FIG_NUM = [0]  # chapter-relative figure counter via chapter prefix in caption


def para(doc, text="", size=12, bold=False, align="justify", space_after=12,
         space_before=0, italic=False):
    p = doc.add_paragraph()
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT, "justify": WD_ALIGN_PARAGRAPH.JUSTIFY}[align]
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.line_spacing = 1.5
    if text:
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
    return p


def heading(doc, text, size=16, align="center", space_before=0, space_after=12, new_page=False):
    if new_page:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = True
    return p


def add_figure(doc, image_path, caption, ch, width_inches=5.5):
    FIG_NUM[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(image_path, width=Inches(width_inches))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.0
    r = cap.add_run(f"Figure {ch}.{FIG_NUM[0]}: {caption}")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)


def build_chapters(doc):
    # ---------------- CHAPTER 1 ----------------
    heading(doc, "CHAPTER 1: INTRODUCTION", size=16, new_page=True)

    heading(doc, "1.1 Background of the Study", size=14, align="left", space_before=10)
    para(doc, "Machine learning models are increasingly deployed in production systems to support "
              "decision-making across domains such as finance, healthcare, and e-commerce. However, "
              "a model\u2019s performance does not remain static after deployment. Changes in input data "
              "distribution, concept drift, and shifting user behavior can degrade model accuracy over "
              "time. Continuous model monitoring is therefore essential to detect issues early and "
              "maintain trust in AI-driven decisions.")
    para(doc, "This project develops a Model Monitoring Dashboard that enables real-time tracking of "
              "model performance and data drift. Built with Python and Streamlit, the dashboard provides "
              "an interactive interface for data scientists and stakeholders to observe drift metrics, "
              "performance indicators, prediction logs, and alerts.")

    heading(doc, "1.2 Problem Statement", size=14, align="left", space_before=10)
    para(doc, "Once a machine learning model is deployed, there is often no systematic way to monitor "
              "whether the data it receives in production matches the data it was trained on. Without "
              "monitoring, silent failures such as data drift can go undetected until significant business "
              "impact occurs. Existing monitoring tools are often complex, expensive, or require extensive "
              "infrastructure. There is a need for a lightweight, accessible dashboard that can detect "
              "drift, track performance, and generate alerts for timely intervention.")

    heading(doc, "1.3 Objectives of the Study", size=14, align="left", space_before=10)
    para(doc, "The primary objectives of this project are:", space_after=4)
    objectives = [
        "To design and develop a web-based Model Monitoring Dashboard using Python and Streamlit.",
        "To implement statistical data drift detection using the Kolmogorov\u2013Smirnov test.",
        "To monitor model performance metrics (accuracy, precision, recall, F1-score) over time.",
        "To maintain prediction logs with confidence scores and correctness tracking.",
        "To generate automated alerts for drift detection and performance degradation.",
        "To provide visualizations that support interpretation and decision-making.",
    ]
    for obj in objectives:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(obj)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    heading(doc, "1.4 Scope of the Project", size=14, align="left", space_before=10)
    para(doc, "The dashboard monitors a binary classification model (loan approval prediction). It "
              "compares reference (training) data with current (production) data, detects feature-level "
              "drift, computes performance metrics, displays recent predictions, and raises alerts. "
              "The scope includes data generation, model training, drift detection, metric computation, "
              "and the Streamlit frontend. Retraining and model deployment pipelines are out of scope "
              "for this version but are identified as future work.")

    heading(doc, "1.5 Organization of the Report", size=14, align="left", space_before=10)
    para(doc, "The report is organized as follows:", space_after=4)
    org = [
        "Chapter 1 \u2013 Introduction: background, problem statement, objectives, scope, and organization.",
        "Chapter 2 \u2013 Literature Review: review of existing work, comparative analysis, and gap identification.",
        "Chapter 3 \u2013 System Analysis & Feasibility Study: existing system, proposed system, and feasibility analysis.",
        "Chapter 4 \u2013 System Design: use case, DFD, class, activity, and database diagrams.",
        "Chapter 5 \u2013 Implementation & Results: tools, implementation details, test cases, results, and discussion.",
        "Chapter 6 \u2013 Conclusion and Future Scope.",
        "References and Appendices.",
    ]
    for item in org:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(item)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    # ---------------- CHAPTER 2 ----------------
    heading(doc, "CHAPTER 2: LITERATURE REVIEW", size=16, new_page=True)

    heading(doc, "2.1 Review of Existing Work", size=14, align="left", space_before=10)
    para(doc, "Researchers have proposed various approaches to monitor machine learning models in "
              "production. Early work focused on performance monitoring using hold-out test sets and "
              "sliding-window evaluation. As data drift gained attention, statistical methods such as "
              "the Kolmogorov\u2013Smirnov test, Kullback-Leibler divergence, and Population Stability Index "
              "(PSI) were adopted to detect distributional shifts in input features. Open-source libraries "
              "such as Evidently AI, NannyML, and Alibi Detect provide drift detection and monitoring "
              "capabilities, while commercial platforms offer end-to-end model observability.")

    heading(doc, "2.2 Comparative Analysis", size=14, align="left", space_before=10)
    para(doc, "Existing monitoring solutions differ in ease of use, cost, and deployment requirements. "
              "Commercial platforms (e.g., Arize, WhyLabs) offer rich features but require paid licenses "
              "and cloud infrastructure. Open-source libraries are flexible but often demand significant "
              "integration effort and coding. Streamlit-based dashboards provide a lightweight, "
              "Python-native alternative that is easy to deploy and customize, making them suitable for "
              "academic projects and small-to-medium deployments.")

    heading(doc, "2.3 Gap Identification", size=14, align="left", space_before=10)
    para(doc, "Most existing tools focus on either drift detection or performance monitoring, but few "
              "combine both with an intuitive visual interface accessible to non-engineers. There remains "
              "a gap for an all-in-one, low-cost dashboard that integrates drift statistics, performance "
              "metrics, prediction logging, and alerting in a single interface. This project addresses "
              "that gap by delivering a Streamlit-based Model Monitoring Dashboard.")

    # ---------------- CHAPTER 3 ----------------
    heading(doc, "CHAPTER 3: SYSTEM ANALYSIS & FEASIBILITY STUDY", size=16, new_page=True)

    heading(doc, "3.1 Existing System", size=14, align="left", space_before=10)
    para(doc, "In many organizations, model monitoring is performed manually or through fragmented "
              "scripts. Data scientists periodically retrain models and compare metrics offline, but "
              "there is no centralized dashboard to visualize drift or track predictions in real time. "
              "This reactive approach leads to delayed detection of performance degradation.")

    heading(doc, "3.2 Proposed System", size=14, align="left", space_before=10)
    para(doc, "The proposed system is a web-based dashboard that continuously monitors a deployed ML "
              "model. It loads reference and current datasets, runs KS-test drift detection, computes "
              "classification metrics, maintains prediction logs, and raises alerts. The interface is "
              "built with Streamlit and organized into pages: Overview, Data Drift, Performance "
              "Monitoring, Prediction Logs, and Alerts.")

    heading(doc, "3.3 Feasibility Study", size=14, align="left", space_before=10)
    para(doc, "Technical Feasibility: The dashboard uses widely available Python libraries "
              "(Streamlit, pandas, scikit-learn, Plotly, SciPy) and can run on a standard workstation.", space_after=4)
    para(doc, "Economic Feasibility: The solution is built on open-source tools with no licensing "
              "costs, making it economically viable for academic and small-scale use.", space_after=4)
    para(doc, "Operational Feasibility: The interface is user-friendly and requires minimal training. "
              "Alerts and visualizations support quick operational decisions.", space_after=0)

    # ---------------- CHAPTER 4 ----------------
    heading(doc, "CHAPTER 4: SYSTEM DESIGN", size=16, new_page=True)

    heading(doc, "4.1 Use Case Diagram", size=14, align="left", space_before=10)
    para(doc, "The use case diagram (Figure 4.1) shows the interactions between the user/administrator "
              "and the system. The user can view the dashboard overview, monitor data drift, track model "
              "performance, view prediction logs, review alerts, and download reports.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_use_case_diagram.png"),
               "Use Case Diagram of the Model Monitoring Dashboard", 4)

    heading(doc, "4.2 Data Flow Diagram (DFD)", size=14, align="left", space_before=10)
    para(doc, "The DFD (Figure 4.2) illustrates how data flows from source CSV files through ETL and "
              "preprocessing, into drift detection and performance metric computation, and finally to "
              "the Streamlit dashboard for visualization.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_dfd.png"),
               "Data Flow Diagram (Level 0)", 4)

    heading(doc, "4.3 Class Diagram", size=14, align="left", space_before=10)
    para(doc, "The class diagram (Figure 4.3) represents the core modules: DataGenerator, ModelTrainer, "
              "DriftDetector, Metrics, and the Streamlit App, along with their key methods and relationships.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_class_diagram.png"),
               "Class Diagram", 4)

    heading(doc, "4.4 Activity Diagram", size=14, align="left", space_before=10)
    para(doc, "The activity diagram (Figure 4.4) describes the monitoring workflow: loading data, "
              "training/loading the model, running drift detection, computing metrics, rendering the "
              "dashboard, and ending the process.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_activity_diagram.png"),
               "Activity Diagram \u2013 Monitoring Workflow", 4)

    heading(doc, "4.5 Database Design", size=14, align="left", space_before=10)
    para(doc, "The entity relationship diagram (Figure 4.5) defines the data structures used to store "
              "prediction logs, drift results, and alerts.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_er_diagram.png"),
               "Entity Relationship Diagram \u2013 Database Design", 4)

    para(doc, "Figure 4.6 shows the three-tier system architecture comprising the presentation layer "
              "(Streamlit), application layer (Python business logic), and data layer (CSV datasets and "
              "the trained model).", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_architecture.png"),
               "Three-Tier System Architecture", 4)

    # ---------------- CHAPTER 5 ----------------
    heading(doc, "CHAPTER 5: IMPLEMENTATION & RESULTS", size=16, new_page=True)

    heading(doc, "5.1 Tools & Technologies Used", size=14, align="left", space_before=10)
    para(doc, "The following tools and technologies were used in this project:", space_after=4)
    tools = [
        "Language: Python 3.12",
        "Frontend: Streamlit",
        "Data Handling: pandas, NumPy",
        "Machine Learning: scikit-learn (Random Forest)",
        "Statistical Testing: SciPy (Kolmogorov\u2013Smirnov test)",
        "Visualization: Plotly, Matplotlib, Seaborn",
        "Model Serialization: joblib",
    ]
    for t in tools:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(t)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    heading(doc, "5.2 Implementation Details", size=14, align="left", space_before=10)
    para(doc, "Implementation followed these steps:", space_after=4)
    steps = [
        "Synthetic reference (training) and current (production) datasets were generated with intentional distribution shifts to simulate drift.",
        "A Random Forest classifier was trained on the reference data and serialized using joblib.",
        "Drift detection was implemented using the two-sample KS test for each numerical feature.",
        "Classification metrics (accuracy, precision, recall, F1) were computed for both datasets.",
        "The Streamlit dashboard was built with five pages: Overview, Data Drift, Performance Monitoring, Prediction Logs, and Alerts.",
        "Plots were generated using Plotly for interactivity and Matplotlib for report figures.",
    ]
    for s in steps:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(s)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    heading(doc, "5.3 Test Cases", size=14, align="left", space_before=10)
    para(doc, "Key test cases are summarized below.", space_after=6)
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(["Test ID", "Description", "Expected Result", "Status"]):
        hdr[i].paragraphs[0].add_run(h).bold = True
        hdr[i].paragraphs[0].runs[0].font.name = "Times New Roman"
        hdr[i].paragraphs[0].runs[0].font.size = Pt(11)
    test_cases = [
        ("TC01", "Data loads from reference and current CSVs", "DataFrames loaded with correct shape", "Pass"),
        ("TC02", "Model trains and saves to model.pkl", "Model file created", "Pass"),
        ("TC03", "KS test detects drifted features", "Drifted features flagged (p < 0.05)", "Pass"),
        ("TC04", "Performance metrics computed", "Accuracy, precision, recall, F1 displayed", "Pass"),
        ("TC05", "Dashboard loads all pages", "All 5 pages render without error", "Pass"),
        ("TC06", "Prediction log downloadable", "CSV file downloaded", "Pass"),
    ]
    for tc in test_cases:
        cells = table.add_row().cells
        for i, val in enumerate(tc):
            cells[i].paragraphs[0].add_run(val).font.name = "Times New Roman"
            cells[i].paragraphs[0].runs[0].font.size = Pt(11)
    for cell in table.columns[0].cells:
        set_cell_margins(cell)
    para(doc, "", space_after=6)

    heading(doc, "5.4 Results (Snapshots with explanation)", size=14, align="left", space_before=10)
    para(doc, "The following snapshots present the dashboard results. Each figure is labeled and "
              "explained below.", space_after=8)

    results = [
        (os.path.join(SHOT_DIR, "fig_ks_statistic.png"),
         "KS Statistic per Feature showing data drift. Features age, income, credit score, loan amount, and num_accounts show significant drift (p < 0.05), while employment_years and delinquencies remain stable.", 5.5),
        (os.path.join(SHOT_DIR, "fig_distributions.png"),
         "Distribution comparison of the top three drifted features (Reference vs. Current). Visible shifts confirm the KS test results.", 5.5),
        (os.path.join(SHOT_DIR, "fig_all_distributions.png"),
         "Distribution comparison of all seven features between reference and current datasets.", 6.0),
        (os.path.join(SHOT_DIR, "fig_performance.png"),
         "Model performance comparison: accuracy, precision, recall, and F1-score for reference vs. current data. Accuracy drops from 0.862 (reference) to 0.791 (current).", 5.5),
        (os.path.join(SHOT_DIR, "fig_confusion_matrix.png"),
         "Confusion matrix for current (production) data showing true positives, true negatives, false positives, and false negatives.", 5.0),
        (os.path.join(SHOT_DIR, "fig_probability_distribution.png"),
         "Distribution of model approval probabilities for current data, with the 0.5 classification threshold marked.", 5.5),
        (os.path.join(SHOT_DIR, "fig_accuracy_trend.png"),
         "Accuracy trend across reference and current datasets, highlighting the decline in production.", 5.5),
        (os.path.join(SHOT_DIR, "fig_drift_donut.png"),
         "Feature drift status summary showing the proportion of drifted vs. stable features.", 4.0),
        (os.path.join(SHOT_DIR, "fig_correlation_heatmap.png"),
         "Feature correlation heatmap for current data, useful for understanding multicollinearity.", 5.5),
        (os.path.join(SHOT_DIR, "fig_scatter_income_credit.png"),
         "Scatter plot of income vs. credit score colored by loan approval for current data.", 5.5),
        (os.path.join(SHOT_DIR, "fig_concept_drift_meta.png"),
         "Concept drift detection via meta-classifier ROC-AUC. AUC > 0.70 indicates significant "
         "distributional shift between reference and production data.", 5.0),
        (os.path.join(SHOT_DIR, "fig_concept_drift_psi.png"),
         "Population Stability Index (PSI) per feature. PSI > 0.25 indicates a significant shift "
         "in that feature's distribution.", 5.5),
        (os.path.join(SHOT_DIR, "fig_ab_testing.png"),
         "A/B model testing: Random Forest vs. Logistic Regression compared on production data "
         "using accuracy, precision, recall, and F1-score.", 5.5),
        (os.path.join(SHOT_DIR, "fig_model_versions.png"),
         "Model version history showing accuracy of each retrained model version. The active "
         "version is highlighted in blue.", 5.0),
    ]
    for img_path, caption, width in results:
        add_figure(doc, img_path, caption, 5, width_inches=width)

    heading(doc, "5.6 Advanced Features", size=14, align="left", space_before=10)
    para(doc, "The dashboard includes the following advanced monitoring capabilities:", space_after=4)
    adv = [
        "Live Streaming Simulation: A background simulator generates production-like records, scores "
        "them through the active model, and persists predictions to SQLite with periodic drift checks.",
        "Concept Drift Detection: Uses a meta-classifier (domain classifier), Population Stability "
        "Index (PSI), and performance decay analysis to detect changes in the input-target relationship.",
        "Automated Retraining Pipeline: When drift exceeds a configurable threshold, the system "
        "automatically retrains the model on combined reference + production data, versions it "
        "(v1, v2, ...), and promotes it to active in the database.",
        "A/B Model Testing: Trains and compares Random Forest and Logistic Regression models "
        "side-by-side on current data to recommend the better-performing model.",
        "Cloud Deployment: Dockerfile, Streamlit Cloud configuration, and deployment instructions "
        "are provided for production deployment.",
    ]
    for a in adv:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(a)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    heading(doc, "5.7 Discussion", size=14, align="left", space_before=10)
    para(doc, "The results confirm that data drift occurred in production, particularly in age, income, "
              "and credit score. The decline in accuracy from 0.862 (reference) to 0.791 (current) "
              "demonstrates the impact of drift on model performance. The dashboard successfully "
              "detected these shifts and provided visual evidence to support retraining decisions. "
              "Advanced features such as automated retraining and concept drift detection further "
              "strengthen the system's ability to maintain model reliability in production.", space_after=0)

    # ---------------- CHAPTER 6 ----------------
    heading(doc, "CHAPTER 6: CONCLUSION AND FUTURE SCOPE", size=16, new_page=True)
    para(doc, "This project successfully designed and implemented a Model Monitoring Dashboard using "
              "Python and Streamlit. The dashboard detects data drift using the Kolmogorov\u2013Smirnov "
              "test, monitors classification performance, maintains prediction logs, and raises alerts "
              "for significant issues. Advanced capabilities include live streaming simulation, concept "
              "drift detection (meta-classifier, PSI, performance decay), automated model retraining "
              "with versioning, A/B model testing, and cloud deployment configuration. Experimental "
              "results on synthetic loan-approval data confirmed that production data drift leads to "
              "measurable accuracy decline, validating the need for continuous monitoring.", space_after=10)
    para(doc, "Future Scope:", space_after=4)
    future = [
        "Integrate real-time streaming data ingestion via Kafka/WebSocket instead of the batch simulator.",
        "Add user authentication and role-based access control for multi-tenant deployments.",
        "Extend monitoring to regression and multi-class classification models.",
        "Deploy on a cloud platform (AWS, Azure, Heroku, or Streamlit Cloud) with a managed database.",
        "Implement automated CI/CD pipelines for model and dashboard updates.",
    ]
    for f in future:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(f)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    # ---------------- CHAPTER 7 ----------------
    heading(doc, "CHAPTER 7: ADVANCED FEATURES & DEPLOYMENT", size=16, new_page=True)
    heading(doc, "7.1 System Architecture (Three-Tier with Advanced Modules)", size=14, align="left", space_before=8)
    para(doc, "The extended architecture adds a streaming layer, concept drift engine, retraining "
              "pipeline, and A/B testing module on top of the core monitoring dashboard. All state is "
              "persisted in SQLite for durability across sessions.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_architecture.png"),
               "Extended Three-Tier System Architecture", 7)

    heading(doc, "7.2 Live Streaming Simulation", size=14, align="left", space_before=8)
    para(doc, "A background thread generates production-like records every few seconds, scores them "
              "through the active model, and writes predictions to SQLite. Drift is checked "
              "periodically on the live stream. This demonstrates real-time monitoring without "
              "external infrastructure such as Kafka.", space_after=8)

    heading(doc, "7.3 Concept Drift Detection", size=14, align="left", space_before=8)
    para(doc, "Three signals are used: (1) a meta-classifier trained to distinguish reference from "
              "production rows (ROC-AUC > 0.70 indicates shift), (2) Population Stability Index "
              "(PSI > 0.25 per feature), and (3) model performance decay (accuracy drop > 5%). "
              "Results are shown in Figures 7.2 and 7.3.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_concept_drift_meta.png"),
               "Concept Drift — Meta-Classifier ROC-AUC", 7)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_concept_drift_psi.png"),
               "Population Stability Index per Feature", 7)

    heading(doc, "7.4 Automated Retraining Pipeline", size=14, align="left", space_before=8)
    para(doc, "When the number of drifted features exceeds a threshold, the pipeline retrains a "
              "Random Forest on combined reference + production data, versions the model (v1, v2, "
              "v3, ...), and promotes it to active in SQLite. Version history is shown in Figure 7.4.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_model_versions.png"),
               "Model Version History", 7)

    heading(doc, "7.5 A/B Model Testing", size=14, align="left", space_before=8)
    para(doc, "Random Forest and Logistic Regression models are trained and compared side-by-side on "
              "current production data using accuracy, precision, recall, and F1-score. The "
              "better-performing model is recommended. Results are shown in Figure 7.5.", space_after=8)
    add_figure(doc, os.path.join(SHOT_DIR, "fig_ab_testing.png"),
               "A/B Model Testing — Production Performance", 7)

    heading(doc, "7.6 Cloud Deployment", size=14, align="left", space_before=8)
    para(doc, "The project includes a Dockerfile, Streamlit Cloud configuration (.streamlit/config.toml), "
              "and deployment instructions. The dashboard can be deployed on Streamlit Cloud, Heroku, "
              "or any Docker-compatible platform. For production, SQLite should be replaced with "
              "PostgreSQL and authentication should be added.", space_after=0)

    # ---------------- REFERENCES ----------------
    heading(doc, "REFERENCES", size=16, new_page=True)
    references = [
        "[1] J. K. Author, \u201cTitle of paper,\u201d presented at the Abbreviated Name of Conf., City of Conf., Abbrev. State, Country, Month and day(s), year, Paper number.",
        "[2] J. K. Author, \u201cTitle of paper,\u201d in Abbreviated Name of Conf., (location of conference is optional), (Month and day(s) if provided) year, pp. xxx\u2013xxx.",
        "[3] Streamlit, \u201cStreamlit: The fastest way to build data apps.\u201d [Online]. Available: https://streamlit.io",
        "[4] F. Pedregosa et al., \u201cScikit-learn: Machine Learning in Python,\u201d Journal of Machine Learning Research, vol. 12, pp. 2825\u20132830, 2011.",
        "[5] Wes McKinney, \u201cData Structures for Statistical Computing in Python,\u201d Proceedings of the 9th Python in Science Conference, 2010.",
        "[6] Evidently AI, \u201cOpen-source tools to evaluate, test and monitor ML models.\u201d [Online]. Available: https://evidentlyai.com",
        "[7] Plotly, \u201cInteractive plotting for Python.\u201d [Online]. Available: https://plotly.com",
    ]
    for ref in references:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.line_spacing = 1.5
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)

    # ---------------- APPENDICES ----------------
    heading(doc, "APPENDICES", size=16, new_page=True)
    heading(doc, "Table Structures", size=14, align="left", space_before=8)
    para(doc, "Appendix A lists the database table structures used by the dashboard.", space_after=6)
    para(doc, "Table 5.1: predictions table structure", size=12, align="center", space_after=4, bold=True)
    t2 = doc.add_table(rows=1, cols=2)
    t2.style = "Table Grid"
    hc = t2.rows[0].cells
    hc[0].paragraphs[0].add_run("Column").bold = True
    hc[1].paragraphs[0].add_run("Type").bold = True
    for cell in hc:
        cell.paragraphs[0].runs[0].font.name = "Times New Roman"
        cell.paragraphs[0].runs[0].font.size = Pt(11)
    pred_cols = [
        ("prediction_id", "INT PRIMARY KEY"),
        ("age", "FLOAT"),
        ("income", "FLOAT"),
        ("credit_score", "FLOAT"),
        ("loan_amount", "FLOAT"),
        ("predicted_approved", "INT"),
        ("approval_probability", "FLOAT"),
        ("actual_approved", "INT"),
        ("timestamp", "DATETIME"),
    ]
    for col, typ in pred_cols:
        cells = t2.add_row().cells
        cells[0].paragraphs[0].add_run(col).font.name = "Times New Roman"
        cells[0].paragraphs[0].runs[0].font.size = Pt(11)
        cells[1].paragraphs[0].add_run(typ).font.name = "Times New Roman"
        cells[1].paragraphs[0].runs[0].font.size = Pt(11)

    heading(doc, "Additional Screenshots", size=14, align="left", space_before=12)
    para(doc, "Appendix B contains additional screenshots of the dashboard interface.", space_after=8)

print("report_chapters module ready.")
print(f"SHOT_DIR = {SHOT_DIR}")
