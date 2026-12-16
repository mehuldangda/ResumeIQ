"""Skill taxonomy, synonym normalization, lightweight NLP term discovery, and partial skill matching."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Dict, List, Sequence, Tuple

import nltk


@dataclass(frozen=True)
class SkillSpec:
    """Canonical skill entry with category, domain affinity, and regex aliases."""

    name: str
    category: str
    domains: Tuple[str, ...]
    aliases: Tuple[str, ...]
    case_sensitive_aliases: Tuple[str, ...] = ()


SKILL_CATALOG: Tuple[SkillSpec, ...] = (
    # Programming Languages
    SkillSpec("Python", "Programming Languages", ("Software Engineering", "Data Science", "DevOps", "Cybersecurity"), ("python", "python3")),
    SkillSpec("Java", "Programming Languages", ("Software Engineering",), ("java", "core java", "java ee")),
    SkillSpec("C++", "Programming Languages", ("Software Engineering",), ("c++", "cpp")),
    SkillSpec("C#", "Programming Languages", ("Software Engineering",), ("c#", "csharp")),
    SkillSpec("C", "Programming Languages", ("Software Engineering",), (), ("C",)),
    SkillSpec("JavaScript", "Programming Languages", ("Software Engineering",), ("javascript", "ecmascript", "es6"), ("JS",)),
    SkillSpec("TypeScript", "Programming Languages", ("Software Engineering",), ("typescript",), ("TS",)),
    SkillSpec("Go", "Programming Languages", ("Software Engineering", "DevOps"), ("golang", "go programming", "go language"), ("Go",)),
    SkillSpec("Rust", "Programming Languages", ("Software Engineering",), ("rust", "rustlang")),
    SkillSpec("SQL", "Programming Languages", ("Data Science", "Software Engineering", "Product Management"), ("sql", "structured query language")),
    SkillSpec("R", "Programming Languages", ("Data Science",), ("r programming", "r language", "rstudio"), ("R",)),
    SkillSpec("Bash", "Programming Languages", ("DevOps", "Cybersecurity"), ("bash", "shell scripting", "shell script")),
    SkillSpec("VBA", "Programming Languages", ("Finance",), ("vba", "visual basic for applications")),
    SkillSpec("HTML/CSS", "Programming Languages", ("UI/UX Design", "Software Engineering"), ("html/css", "html", "html5", "css", "css3")),

    # Frameworks & Libraries
    SkillSpec("React", "Frameworks", ("Software Engineering",), ("react", "react.js", "reactjs")),
    SkillSpec("Next.js", "Frameworks", ("Software Engineering",), ("next.js", "nextjs", "next js")),
    SkillSpec("Angular", "Frameworks", ("Software Engineering",), ("angular", "angularjs")),
    SkillSpec("Vue.js", "Frameworks", ("Software Engineering",), ("vue.js", "vuejs", "vue")),
    SkillSpec("Node.js", "Frameworks", ("Software Engineering",), ("node.js", "nodejs", "node js")),
    SkillSpec("Express.js", "Frameworks", ("Software Engineering",), ("express.js", "expressjs", "express js")),
    SkillSpec(".NET", "Frameworks", ("Software Engineering",), (".net", "dotnet", "asp.net", ".net core")),
    SkillSpec("Django", "Frameworks", ("Software Engineering",), ("django", "django rest framework")),
    SkillSpec("Flask", "Frameworks", ("Software Engineering",), ("flask",)),
    SkillSpec("FastAPI", "Frameworks", ("Software Engineering",), ("fastapi", "fast api")),
    SkillSpec("Spring Boot", "Frameworks", ("Software Engineering",), ("spring boot", "springboot")),
    SkillSpec("Tailwind CSS", "Frameworks", ("Software Engineering", "UI/UX Design"), ("tailwind", "tailwind css", "tailwindcss")),
    SkillSpec("Bootstrap", "Frameworks", ("Software Engineering", "UI/UX Design"), ("bootstrap",)),
    SkillSpec("REST APIs", "Frameworks", ("Software Engineering",), ("rest api", "rest apis", "restful api", "restful apis", "restful")),
    SkillSpec("GraphQL", "Frameworks", ("Software Engineering",), ("graphql",)),
    SkillSpec("gRPC", "Frameworks", ("Software Engineering",), ("grpc",)),
    SkillSpec("Microservices", "Frameworks", ("Software Engineering",), ("microservice", "microservices")),
    SkillSpec("System Design", "Frameworks", ("Software Engineering",), ("system design",)),
    SkillSpec("OOP", "Frameworks", ("Software Engineering",), ("object-oriented programming", "object oriented programming", "oops"), ("OOP",)),
    SkillSpec("Data Structures and Algorithms", "Frameworks", ("Software Engineering",), ("data structures and algorithms", "data structures & algorithms", "data structures"), ("DSA",)),
    SkillSpec("DBMS", "Frameworks", ("Software Engineering", "Data Science"), ("dbms", "database management system", "database management systems")),
    SkillSpec("Operating Systems", "Frameworks", ("Software Engineering", "DevOps"), ("operating system", "operating systems")),
    SkillSpec("Computer Networks", "Frameworks", ("Software Engineering", "Cybersecurity"), ("computer network", "computer networks")),
    SkillSpec("Software Testing", "Frameworks", ("Software Engineering",), ("software testing", "unit testing", "integration testing", "test automation", "tdd")),
    SkillSpec("Pytest", "Frameworks", ("Software Engineering",), ("pytest",)),
    SkillSpec("Selenium", "Frameworks", ("Software Engineering",), ("selenium",)),

    # Databases
    SkillSpec("PostgreSQL", "Databases", ("Software Engineering", "Data Science"), ("postgresql", "postgres")),
    SkillSpec("MySQL", "Databases", ("Software Engineering", "Data Science"), ("mysql",)),
    SkillSpec("SQLite", "Databases", ("Software Engineering",), ("sqlite",)),
    SkillSpec("Oracle", "Databases", ("Software Engineering", "Finance"), ("oracle db", "oracle database")),
    SkillSpec("MongoDB", "Databases", ("Software Engineering",), ("mongodb", "mongo")),
    SkillSpec("Redis", "Databases", ("Software Engineering",), ("redis",)),
    SkillSpec("Elasticsearch", "Databases", ("Software Engineering",), ("elasticsearch", "elastic search")),
    SkillSpec("BigQuery", "Databases", ("Data Science",), ("bigquery", "big query")),
    SkillSpec("Redshift", "Databases", ("Data Science",), ("redshift",)),
    SkillSpec("Data Modeling", "Databases", ("Data Science",), ("data modeling", "data modelling")),

    # Cloud
    SkillSpec("AWS", "Cloud", ("DevOps", "Software Engineering"), ("aws", "amazon web services")),
    SkillSpec("Azure", "Cloud", ("DevOps", "Software Engineering"), ("azure", "microsoft azure")),
    SkillSpec("GCP", "Cloud", ("DevOps", "Software Engineering"), ("gcp", "google cloud", "google cloud platform")),
    SkillSpec("EKS", "Cloud", ("DevOps",), ("eks", "elastic kubernetes service")),
    SkillSpec("GKE", "Cloud", ("DevOps",), ("gke", "google kubernetes engine")),
    SkillSpec("CloudFormation", "Cloud", ("DevOps",), ("cloudformation",)),
    SkillSpec("Cloud Security (AWS/GCP)", "Cloud", ("Cybersecurity",), ("cloud security (aws/gcp)", "cloud security")),

    # Data Science
    SkillSpec("Data Analysis", "Data Science", ("Data Science",), ("data analysis", "data analytics", "exploratory data analysis", "eda")),
    SkillSpec("Data Visualization", "Data Science", ("Data Science",), ("data visualization", "data visualisation")),
    SkillSpec("Pandas", "Data Science", ("Data Science",), ("pandas",)),
    SkillSpec("NumPy", "Data Science", ("Data Science",), ("numpy",)),
    SkillSpec("Matplotlib", "Data Science", ("Data Science",), ("matplotlib",)),
    SkillSpec("Seaborn", "Data Science", ("Data Science",), ("seaborn",)),
    SkillSpec("Statistics", "Data Science", ("Data Science",), ("statistics", "statistical analysis")),
    SkillSpec("Hypothesis Testing", "Data Science", ("Data Science",), ("hypothesis testing",)),
    SkillSpec("A/B Testing", "Data Science", ("Data Science", "Product Management", "UI/UX Design"), ("a/b testing", "ab testing")),
    SkillSpec("Time Series", "Data Science", ("Data Science",), ("time series", "time-series")),
    SkillSpec("Power BI", "Data Science", ("Data Science",), ("power bi", "powerbi")),
    SkillSpec("Tableau", "Data Science", ("Data Science",), ("tableau",)),
    SkillSpec("Looker", "Data Science", ("Data Science",), ("looker",)),
    SkillSpec("Spark", "Data Science", ("Data Science",), ("spark", "apache spark", "pyspark")),
    SkillSpec("Kafka", "Data Science", ("Data Science", "Software Engineering"), ("kafka", "apache kafka")),
    SkillSpec("Airflow", "Data Science", ("Data Science",), ("airflow", "apache airflow")),
    SkillSpec("Hadoop", "Data Science", ("Data Science",), ("hadoop",)),
    SkillSpec("Hive", "Data Science", ("Data Science",), ("hive", "apache hive")),
    SkillSpec("dbt", "Data Science", ("Data Science",), ("dbt",)),

    # Machine Learning
    SkillSpec("Machine Learning", "Machine Learning", ("Data Science",), ("machine learning", "supervised learning", "unsupervised learning"), ("ML",)),
    SkillSpec("Deep Learning", "Machine Learning", ("Data Science",), ("deep learning", "neural network", "neural networks"), ("DL",)),
    SkillSpec("Artificial Intelligence", "Machine Learning", ("Data Science",), ("artificial intelligence", "generative ai", "genai"), ("AI",)),
    SkillSpec("Scikit-learn", "Machine Learning", ("Data Science",), ("scikit-learn", "scikit learn", "sklearn")),
    SkillSpec("TensorFlow", "Machine Learning", ("Data Science",), ("tensorflow", "tf.keras")),
    SkillSpec("PyTorch", "Machine Learning", ("Data Science",), ("pytorch",)),
    SkillSpec("Keras", "Machine Learning", ("Data Science",), ("keras",)),
    SkillSpec("XGBoost", "Machine Learning", ("Data Science",), ("xgboost",)),
    SkillSpec("LightGBM", "Machine Learning", ("Data Science",), ("lightgbm",)),
    SkillSpec("Feature Engineering", "Machine Learning", ("Data Science",), ("feature engineering",)),
    SkillSpec("NLP", "Machine Learning", ("Data Science",), ("natural language processing",), ("NLP",)),
    SkillSpec("Computer Vision", "Machine Learning", ("Data Science",), ("computer vision",)),
    SkillSpec("BERT", "Machine Learning", ("Data Science",), ("bert",)),
    SkillSpec("Transformers", "Machine Learning", ("Data Science",), ("transformers", "transformer")),
    SkillSpec("MLflow", "Machine Learning", ("Data Science",), ("mlflow",)),
    SkillSpec("Kubeflow", "Machine Learning", ("Data Science",), ("kubeflow",)),

    # DevOps & Tools
    SkillSpec("Docker", "DevOps", ("DevOps", "Software Engineering"), ("docker", "dockerfile")),
    SkillSpec("Kubernetes", "DevOps", ("DevOps", "Software Engineering"), ("kubernetes", "k8s")),
    SkillSpec("CI/CD", "DevOps", ("DevOps", "Software Engineering"), ("ci/cd", "ci cd", "continuous integration", "continuous deployment")),
    SkillSpec("Terraform", "DevOps", ("DevOps", "Software Engineering"), ("terraform",)),
    SkillSpec("Ansible", "DevOps", ("DevOps",), ("ansible",)),
    SkillSpec("Pulumi", "DevOps", ("DevOps",), ("pulumi",)),
    SkillSpec("Jenkins", "DevOps", ("DevOps", "Software Engineering"), ("jenkins",)),
    SkillSpec("GitHub Actions", "DevOps", ("DevOps", "Software Engineering"), ("github actions",)),
    SkillSpec("GitLab CI", "DevOps", ("DevOps",), ("gitlab ci", "gitlab ci/cd")),
    SkillSpec("ArgoCD", "DevOps", ("DevOps",), ("argocd", "argo cd")),
    SkillSpec("FluxCD", "DevOps", ("DevOps",), ("fluxcd", "flux cd")),
    SkillSpec("Helm", "DevOps", ("DevOps",), ("helm",)),
    SkillSpec("Linux", "DevOps", ("DevOps", "Software Engineering"), ("linux", "ubuntu", "centos", "unix")),
    SkillSpec("Nginx", "DevOps", ("DevOps",), ("nginx",)),
    SkillSpec("HAProxy", "DevOps", ("DevOps",), ("haproxy",)),
    SkillSpec("Prometheus", "DevOps", ("DevOps",), ("prometheus",)),
    SkillSpec("Grafana", "DevOps", ("DevOps",), ("grafana",)),
    SkillSpec("Datadog", "DevOps", ("DevOps",), ("datadog",)),
    SkillSpec("New Relic", "DevOps", ("DevOps",), ("new relic",)),
    SkillSpec("Loki", "DevOps", ("DevOps",), ("loki",)),
    SkillSpec("Consul", "DevOps", ("DevOps",), ("consul",)),
    SkillSpec("Istio", "DevOps", ("DevOps",), ("istio",)),
    SkillSpec("Service Mesh", "DevOps", ("DevOps",), ("service mesh",)),
    SkillSpec("Vault", "DevOps", ("DevOps",), ("vault", "hashicorp vault")),
    SkillSpec("Infrastructure as Code", "DevOps", ("DevOps",), ("infrastructure as code",), ("IaC",)),
    SkillSpec("Site Reliability Engineering", "DevOps", ("DevOps",), ("site reliability engineering",), ("SRE",)),
    SkillSpec("Git", "DevOps", ("Software Engineering", "DevOps"), ("git",)),
    SkillSpec("GitHub", "DevOps", ("Software Engineering", "DevOps"), ("github",)),
    SkillSpec("RabbitMQ", "DevOps", ("Software Engineering",), ("rabbitmq",)),

    # Cybersecurity
    SkillSpec("CEH", "Cybersecurity", ("Cybersecurity",), ("ceh", "certified ethical hacker")),
    SkillSpec("CISSP", "Cybersecurity", ("Cybersecurity",), ("cissp",)),
    SkillSpec("OSCP", "Cybersecurity", ("Cybersecurity",), ("oscp",)),
    SkillSpec("ISO 27001", "Cybersecurity", ("Cybersecurity",), ("iso 27001", "iso27001")),
    SkillSpec("NIST Framework", "Cybersecurity", ("Cybersecurity",), ("nist framework", "nist")),
    SkillSpec("OWASP Top 10", "Cybersecurity", ("Cybersecurity",), ("owasp top 10", "owasp")),
    SkillSpec("Penetration Testing", "Cybersecurity", ("Cybersecurity",), ("penetration testing", "pentesting")),
    SkillSpec("Vulnerability Assessment", "Cybersecurity", ("Cybersecurity",), ("vulnerability assessment",)),
    SkillSpec("Incident Response", "Cybersecurity", ("Cybersecurity",), ("incident response",)),
    SkillSpec("Threat Intelligence", "Cybersecurity", ("Cybersecurity",), ("threat intelligence",)),
    SkillSpec("SIEM", "Cybersecurity", ("Cybersecurity",), ("siem",)),
    SkillSpec("SOC Operations", "Cybersecurity", ("Cybersecurity",), ("soc operations",)),
    SkillSpec("Splunk", "Cybersecurity", ("Cybersecurity",), ("splunk",)),
    SkillSpec("Wireshark", "Cybersecurity", ("Cybersecurity",), ("wireshark",)),
    SkillSpec("Metasploit", "Cybersecurity", ("Cybersecurity",), ("metasploit",)),
    SkillSpec("Burp Suite", "Cybersecurity", ("Cybersecurity",), ("burp suite",)),
    SkillSpec("Network Security", "Cybersecurity", ("Cybersecurity",), ("network security",)),
    SkillSpec("Firewalls", "Cybersecurity", ("Cybersecurity",), ("firewalls", "firewall")),
    SkillSpec("Cryptography", "Cybersecurity", ("Cybersecurity",), ("cryptography",)),
    SkillSpec("PKI", "Cybersecurity", ("Cybersecurity",), ("pki", "public key infrastructure")),
    SkillSpec("IAM", "Cybersecurity", ("Cybersecurity",), ("iam", "identity and access management")),
    SkillSpec("DLP", "Cybersecurity", ("Cybersecurity",), ("dlp", "data loss prevention")),
    SkillSpec("Forensics", "Cybersecurity", ("Cybersecurity",), ("forensics", "digital forensics")),
    SkillSpec("Zero Trust", "Cybersecurity", ("Cybersecurity",), ("zero trust",)),

    # Product Management
    SkillSpec("Product Analytics", "Product Management", ("Product Management",), ("product analytics",)),
    SkillSpec("Roadmapping", "Product Management", ("Product Management",), ("roadmapping", "product roadmap")),
    SkillSpec("PRD Writing", "Product Management", ("Product Management",), ("prd writing", "prd")),
    SkillSpec("Feature Prioritisation", "Product Management", ("Product Management",), ("feature prioritisation", "feature prioritization")),
    SkillSpec("RICE Framework", "Product Management", ("Product Management",), ("rice framework",)),
    SkillSpec("MoSCoW", "Product Management", ("Product Management",), ("moscow",)),
    SkillSpec("OKRs", "Product Management", ("Product Management",), ("okrs", "okr")),
    SkillSpec("KPIs", "Product Management", ("Product Management",), ("kpis", "kpi")),
    SkillSpec("Agile", "Product Management", ("Product Management",), ("agile",)),
    SkillSpec("Scrum", "Product Management", ("Product Management",), ("scrum",)),
    SkillSpec("Kanban", "Product Management", ("Product Management",), ("kanban",)),
    SkillSpec("JIRA", "Product Management", ("Product Management",), ("jira",)),
    SkillSpec("Confluence", "Product Management", ("Product Management",), ("confluence",)),
    SkillSpec("Miro", "Product Management", ("Product Management",), ("miro",)),
    SkillSpec("Amplitude", "Product Management", ("Product Management",), ("amplitude",)),
    SkillSpec("Mixpanel", "Product Management", ("Product Management",), ("mixpanel",)),
    SkillSpec("Customer Discovery", "Product Management", ("Product Management",), ("customer discovery",)),
    SkillSpec("Competitive Analysis", "Product Management", ("Product Management",), ("competitive analysis",)),
    SkillSpec("Go-to-Market Strategy", "Product Management", ("Product Management",), ("go-to-market strategy", "gtm strategy", "go to market")),
    SkillSpec("Stakeholder Management", "Product Management", ("Product Management",), ("stakeholder management",)),

    # UI/UX
    SkillSpec("Figma", "UI/UX", ("UI/UX Design", "Product Management"), ("figma",)),
    SkillSpec("Sketch", "UI/UX", ("UI/UX Design",), ("sketch",)),
    SkillSpec("Adobe XD", "UI/UX", ("UI/UX Design",), ("adobe xd",)),
    SkillSpec("InVision", "UI/UX", ("UI/UX Design",), ("invision",)),
    SkillSpec("Framer", "UI/UX", ("UI/UX Design",), ("framer",)),
    SkillSpec("Zeplin", "UI/UX", ("UI/UX Design",), ("zeplin",)),
    SkillSpec("Principle", "UI/UX", ("UI/UX Design",), ("principle",)),
    SkillSpec("Lottie", "UI/UX", ("UI/UX Design",), ("lottie",)),
    SkillSpec("Wireframing", "UI/UX", ("UI/UX Design", "Product Management"), ("wireframing", "wireframes")),
    SkillSpec("Prototyping", "UI/UX", ("UI/UX Design",), ("prototyping",)),
    SkillSpec("User Research", "UI/UX", ("UI/UX Design", "Product Management"), ("user research",)),
    SkillSpec("Usability Testing", "UI/UX", ("UI/UX Design", "Product Management"), ("usability testing",)),
    SkillSpec("Design Systems", "UI/UX", ("UI/UX Design",), ("design systems", "design system")),
    SkillSpec("Design Thinking", "UI/UX", ("UI/UX Design",), ("design thinking",)),
    SkillSpec("Information Architecture", "UI/UX", ("UI/UX Design",), ("information architecture",)),
    SkillSpec("Interaction Design", "UI/UX", ("UI/UX Design",), ("interaction design",)),
    SkillSpec("Visual Design", "UI/UX", ("UI/UX Design",), ("visual design",)),
    SkillSpec("Motion Design", "UI/UX", ("UI/UX Design",), ("motion design",)),
    SkillSpec("Card Sorting", "UI/UX", ("UI/UX Design",), ("card sorting",)),
    SkillSpec("Heuristic Evaluation", "UI/UX", ("UI/UX Design",), ("heuristic evaluation",)),
    SkillSpec("User Flows", "UI/UX", ("UI/UX Design",), ("user flows",)),
    SkillSpec("Storyboarding", "UI/UX", ("UI/UX Design",), ("storyboarding",)),
    SkillSpec("Accessibility (WCAG)", "UI/UX", ("UI/UX Design",), ("accessibility (wcag)", "wcag", "accessibility")),

    # Marketing
    SkillSpec("SEO", "Marketing", ("Marketing",), ("seo", "search engine optimization")),
    SkillSpec("SEM", "Marketing", ("Marketing",), ("sem", "search engine marketing")),
    SkillSpec("PPC", "Marketing", ("Marketing",), ("ppc", "pay per click")),
    SkillSpec("Google Ads", "Marketing", ("Marketing",), ("google ads",)),
    SkillSpec("Google Analytics", "Marketing", ("Marketing",), ("google analytics",)),
    SkillSpec("Meta Ads", "Marketing", ("Marketing",), ("meta ads", "facebook ads")),
    SkillSpec("LinkedIn Ads", "Marketing", ("Marketing",), ("linkedin ads",)),
    SkillSpec("Programmatic Advertising", "Marketing", ("Marketing",), ("programmatic advertising",)),
    SkillSpec("Content Marketing", "Marketing", ("Marketing",), ("content marketing",)),
    SkillSpec("Copywriting", "Marketing", ("Marketing",), ("copywriting",)),
    SkillSpec("Email Marketing", "Marketing", ("Marketing",), ("email marketing",)),
    SkillSpec("Social Media", "Marketing", ("Marketing",), ("social media", "social media marketing")),
    SkillSpec("Influencer Marketing", "Marketing", ("Marketing",), ("influencer marketing",)),
    SkillSpec("Affiliate Marketing", "Marketing", ("Marketing",), ("affiliate marketing",)),
    SkillSpec("Video Marketing", "Marketing", ("Marketing",), ("video marketing",)),
    SkillSpec("Brand Strategy", "Marketing", ("Marketing",), ("brand strategy",)),
    SkillSpec("Community Management", "Marketing", ("Marketing",), ("community management",)),
    SkillSpec("Conversion Rate Optimisation", "Marketing", ("Marketing",), ("conversion rate optimisation", "conversion rate optimization", "cro")),
    SkillSpec("Growth Hacking", "Marketing", ("Marketing", "Product Management"), ("growth hacking",)),
    SkillSpec("Marketing Automation", "Marketing", ("Marketing",), ("marketing automation",)),
    SkillSpec("Marketo", "Marketing", ("Marketing",), ("marketo",)),
    SkillSpec("Market Research", "Marketing", ("Marketing",), ("market research",)),
    SkillSpec("Adobe Suite", "Marketing", ("Marketing",), ("adobe suite", "adobe creative suite")),
    SkillSpec("PR", "Marketing", ("Marketing",), ("public relations",), ("PR",)),

    # Finance
    SkillSpec("CFA", "Finance", ("Finance",), ("cfa",)),
    SkillSpec("CA", "Finance", ("Finance",), ("chartered accountant",), ("CA",)),
    SkillSpec("Financial Modeling", "Finance", ("Finance",), ("financial modeling", "financial modelling")),
    SkillSpec("Financial Reporting", "Finance", ("Finance",), ("financial reporting",)),
    SkillSpec("FP&A", "Finance", ("Finance",), ("fp&a", "financial planning and analysis")),
    SkillSpec("Valuation", "Finance", ("Finance",), ("valuation",)),
    SkillSpec("DCF Analysis", "Finance", ("Finance",), ("dcf analysis", "dcf")),
    SkillSpec("LBO Modeling", "Finance", ("Finance",), ("lbo modeling", "lbo modelling", "lbo")),
    SkillSpec("Equity Research", "Finance", ("Finance",), ("equity research",)),
    SkillSpec("Investment Banking", "Finance", ("Finance",), ("investment banking",)),
    SkillSpec("M&A", "Finance", ("Finance",), ("m&a", "mergers and acquisitions")),
    SkillSpec("Due Diligence", "Finance", ("Finance",), ("due diligence",)),
    SkillSpec("Credit Analysis", "Finance", ("Finance",), ("credit analysis",)),
    SkillSpec("Risk Analysis", "Finance", ("Finance",), ("risk analysis",)),
    SkillSpec("Accounting", "Finance", ("Finance",), ("accounting",)),
    SkillSpec("Auditing", "Finance", ("Finance",), ("auditing",)),
    SkillSpec("GAAP", "Finance", ("Finance",), ("gaap",)),
    SkillSpec("IFRS", "Finance", ("Finance",), ("ifrs",)),
    SkillSpec("Tax Compliance", "Finance", ("Finance",), ("tax compliance",)),
    SkillSpec("Budgeting", "Finance", ("Finance",), ("budgeting",)),
    SkillSpec("Cash Flow Management", "Finance", ("Finance",), ("cash flow management",)),
    SkillSpec("Treasury", "Finance", ("Finance",), ("treasury",)),
    SkillSpec("Bloomberg Terminal", "Finance", ("Finance",), ("bloomberg terminal", "bloomberg")),
    SkillSpec("QuickBooks", "Finance", ("Finance",), ("quickbooks",)),
    SkillSpec("Tally", "Finance", ("Finance",), ("tally",)),
    SkillSpec("SAP", "Finance", ("Finance",), ("sap",)),
    SkillSpec("Oracle Financials", "Finance", ("Finance",), ("oracle financials",)),
    SkillSpec("Excel", "Finance", ("Finance", "Data Science"), ("excel", "ms excel", "microsoft excel")),

    # HR
    SkillSpec("Talent Acquisition", "HR", ("Human Resources",), ("talent acquisition",)),
    SkillSpec("LinkedIn Recruiter", "HR", ("Human Resources",), ("linkedin recruiter",)),
    SkillSpec("Onboarding", "HR", ("Human Resources",), ("onboarding",)),
    SkillSpec("Employee Relations", "HR", ("Human Resources",), ("employee relations",)),
    SkillSpec("Employer Branding", "HR", ("Human Resources",), ("employer branding",)),
    SkillSpec("Compensation & Benefits", "HR", ("Human Resources",), ("compensation & benefits", "compensation and benefits")),
    SkillSpec("Payroll", "HR", ("Human Resources",), ("payroll",)),
    SkillSpec("Performance Management", "HR", ("Human Resources",), ("performance management",)),
    SkillSpec("Training & Development", "HR", ("Human Resources",), ("training & development", "training and development", "l&d")),
    SkillSpec("Succession Planning", "HR", ("Human Resources",), ("succession planning",)),
    SkillSpec("Workforce Planning", "HR", ("Human Resources",), ("workforce planning",)),
    SkillSpec("Organisational Development", "HR", ("Human Resources",), ("organisational development", "organizational development")),
    SkillSpec("Change Management", "HR", ("Human Resources",), ("change management",)),
    SkillSpec("Conflict Resolution", "HR", ("Human Resources",), ("conflict resolution",)),
    SkillSpec("Diversity & Inclusion", "HR", ("Human Resources",), ("diversity & inclusion", "diversity and inclusion", "dei")),
    SkillSpec("Exit Management", "HR", ("Human Resources",), ("exit management",)),
    SkillSpec("Labor Law", "HR", ("Human Resources",), ("labor law", "labour law")),
    SkillSpec("HR Analytics", "HR", ("Human Resources",), ("hr analytics", "people analytics")),
    SkillSpec("HRIS", "HR", ("Human Resources",), ("hris",)),
    SkillSpec("HRMS", "HR", ("Human Resources",), ("hrms",)),
    SkillSpec("Workday", "HR", ("Human Resources",), ("workday",)),
    SkillSpec("SAP HR", "HR", ("Human Resources",), ("sap hr",)),
    SkillSpec("SuccessFactors", "HR", ("Human Resources",), ("successfactors", "success factors")),

    # Sales
    SkillSpec("B2B Sales", "Sales", ("Sales",), ("b2b sales",)),
    SkillSpec("SaaS Sales", "Sales", ("Sales",), ("saas sales",)),
    SkillSpec("Enterprise Sales", "Sales", ("Sales",), ("enterprise sales",)),
    SkillSpec("Solution Selling", "Sales", ("Sales",), ("solution selling",)),
    SkillSpec("SPIN Selling", "Sales", ("Sales",), ("spin selling",)),
    SkillSpec("MEDDIC", "Sales", ("Sales",), ("meddic",)),
    SkillSpec("Account Management", "Sales", ("Sales",), ("account management",)),
    SkillSpec("Customer Success", "Sales", ("Sales",), ("customer success",)),
    SkillSpec("Lead Generation", "Sales", ("Sales",), ("lead generation",)),
    SkillSpec("Cold Outreach", "Sales", ("Sales",), ("cold outreach",)),
    SkillSpec("Pipeline Management", "Sales", ("Sales",), ("pipeline management",)),
    SkillSpec("Revenue Forecasting", "Sales", ("Sales",), ("revenue forecasting",)),
    SkillSpec("Contract Negotiation", "Sales", ("Sales",), ("contract negotiation",)),
    SkillSpec("Negotiation", "Sales", ("Sales",), ("negotiation",)),
    SkillSpec("Proposal Writing", "Sales", ("Sales",), ("proposal writing",)),
    SkillSpec("Demo Skills", "Sales", ("Sales",), ("demo skills", "product demos")),
    SkillSpec("Channel Partnerships", "Sales", ("Sales",), ("channel partnerships",)),
    SkillSpec("Cross-selling", "Sales", ("Sales",), ("cross-selling", "cross selling")),
    SkillSpec("Upselling", "Sales", ("Sales",), ("upselling", "up-selling")),
    SkillSpec("LinkedIn Sales Navigator", "Sales", ("Sales",), ("linkedin sales navigator", "sales navigator")),
    SkillSpec("CRM", "Sales", ("Sales", "Marketing"), ("crm",)),
    SkillSpec("Salesforce", "Sales", ("Sales", "Marketing"), ("salesforce",)),
    SkillSpec("HubSpot", "Sales", ("Sales", "Marketing"), ("hubspot",)),
    SkillSpec("BDR", "Sales", ("Sales",), ("bdr", "business development representative")),
    SkillSpec("SDR", "Sales", ("Sales",), ("sdr", "sales development representative")),
)


def _compile_alias(alias: str, case_sensitive: bool = False) -> re.Pattern[str]:
    """Compile a word-boundary regex preventing false substring collisions."""
    escaped = re.escape(alias).replace(r"\ ", r"\s+")
    if alias.startswith("."):
        left = r"(?<![A-Za-z0-9_])"
    else:
        left = r"(?<![A-Za-z0-9_+#])"
    if alias in {"C", "R", "Go"}:
        left = r"(?:(?<=^)|(?<=[\s,|/•(]))"
        right = r"(?:(?=$)|(?=[,|/•)\s]))"
        if alias == "C":
            left = r"(?<![A-Za-z0-9_./-])"
            right = r"(?![A-Za-z0-9_+#.\-/])"
    elif alias.lower() == "java":
        right = r"(?![A-Za-z0-9_+#]|script)"
    elif alias.lower() == "sap":
        right = r"(?![A-Za-z0-9_+#]|\s+hr)"
    else:
        right = r"(?![A-Za-z0-9_+#])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(f"{left}{escaped}{right}", flags)


_COMPILED_CATALOG: List[Tuple[SkillSpec, List[re.Pattern[str]]]] = []
for _spec in SKILL_CATALOG:
    _pats = [_compile_alias(a, case_sensitive=False) for a in _spec.aliases]
    _pats.extend(_compile_alias(a, case_sensitive=True) for a in _spec.case_sensitive_aliases)
    _COMPILED_CATALOG.append((_spec, _pats))

SKILL_CATEGORY_MAP: Dict[str, str] = {s.name: s.category for s in SKILL_CATALOG}
SKILL_DOMAINS_MAP: Dict[str, Tuple[str, ...]] = {s.name: s.domains for s in SKILL_CATALOG}


def extract_skills(text: str) -> List[str]:
    """Return sorted canonical skills detected in input text."""
    if not text or not isinstance(text, str):
        return []
    found = [spec.name for spec, pats in _COMPILED_CATALOG if any(p.search(text) for p in pats)]
    return sorted(found, key=str.lower)


def extract_skills_by_category(text: str) -> Dict[str, List[str]]:
    """Group extracted skills by their category."""
    grouped: Dict[str, List[str]] = {}
    for skill in extract_skills(text):
        cat = SKILL_CATEGORY_MAP.get(skill, "Other")
        grouped.setdefault(cat, []).append(skill)
    return grouped


def get_skill_category(skill_name: str) -> str:
    """Return category name for a canonical skill."""
    return SKILL_CATEGORY_MAP.get(skill_name, "Other")


def infer_domain_from_skills(skills: Sequence[str]) -> str | None:
    """Infer primary professional domain from a set of detected skills."""
    if not skills:
        return None
    counts: Counter[str] = Counter()
    for s in skills:
        domains = SKILL_DOMAINS_MAP.get(s, ())
        weight = 2 if len(domains) == 1 else 1
        for d in domains:
            counts[d] += weight
    if not counts:
        return None
    top_domain, top_score = counts.most_common(1)[0]
    return top_domain if top_score >= 2 else None


def compute_skill_coverage(resume_skills: Sequence[str], required_skills: Sequence[str]) -> Dict[str, object]:
    """Compute matched skills, missing skills, and required-skill coverage percentage safely."""
    resume_set = set(resume_skills)
    req_list = sorted(set(required_skills), key=str.lower)
    matched = [s for s in req_list if s in resume_set]
    missing = [s for s in req_list if s not in resume_set]
    total = len(req_list)
    coverage_pct: float | None = round((len(matched) / total) * 100.0, 2) if total > 0 else None

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "total_required_skills": total,
        "matched_count": len(matched),
        "coverage_percentage": coverage_pct,
    }


_DESIGNATION_TOKENS = {
    "engineer", "engineers", "developer", "developers", "scientist", "scientists",
    "analyst", "analysts", "architect", "architects", "manager", "managers",
    "lead", "leader", "director", "intern", "interns", "internship", "consultant",
    "specialist", "recruiter", "officer", "associate", "head", "president",
    "vp", "ceo", "cto", "cfo", "ciso", "fde", "sde", "swe", "pm", "tpm",
    "deployment", "founding", "staff", "principal", "senior", "junior",
    "fresher", "executive", "representative",
}

_NON_SKILL_WORDS = {
    "experience", "years", "year", "yrs", "months", "month", "team", "degree",
    "bachelor", "bachelors", "master", "masters", "phd", "diploma", "remote",
    "hybrid", "onsite", "full-time", "full", "time", "part-time", "salary",
    "location", "company", "overview", "summary", "education", "projects",
    "project", "certifications", "certification", "responsibilities",
    "requirements", "qualifications", "perks", "domain", "role", "position",
    "about", "skills", "skill", "technical", "core", "tools", "tool",
    "technologies", "technology", "frameworks", "framework", "languages",
    "language", "platforms", "platform", "knowledge", "understanding",
    "familiarity", "proficiency", "strong", "good", "excellent", "ability",
    "working", "hands-on", "using", "with", "and", "or", "for", "the", "in",
    "on", "of", "to", "a", "an", "etc", "india", "lpa", "cgpa", "gpa", "inr",
    "usd", "linkedin", "github", "email", "phone", "name", "open", "interview",
    "rounds", "preferred", "required", "nice", "have", "bonus", "plus",
    "minimum", "b.tech", "b.e", "m.tech", "m.sc", "b.sc", "mba", "cs", "it",
    "building", "developing", "designing", "deploying", "applications", "models",
}

_SKILL_LINE_PREFIX_RE = re.compile(
    r"^(?:technical\s+skills|core\s+skills|skills|tech\s+stack|technologies|tools|required\s+skills|nice\s+to\s+have|preferred\s+skills)\s*[:|\-]\s*(.+)$",
    re.IGNORECASE,
)
_CAMEL_OR_DOT_TECH_RE = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+\.(?:js|ts|py))\b"
)
_TECH_ACRONYM_RE = re.compile(r"\b(?:RAG|LLM|LLMs|JWT|OAuth|ORM|CRUD|MVC|ETL|ELT|EDA|SDK|TDD|BDD|POSIX)\b")


def _has_noun_tag(phrase: str) -> bool:
    """Use NLTK POS tagging to verify candidate phrase contains a noun/proper-noun token."""
    tokens = [t for t in re.findall(r"[A-Za-z0-9.+#-]+", phrase) if t]
    if not tokens:
        return False
    try:
        tagged = nltk.pos_tag(tokens)
        return any(tag.startswith(("NN", "JJ")) for _, tag in tagged)
    except LookupError:
        return True


def _is_valid_candidate_skill(term: str, known_lower: set[str]) -> bool:
    """Validate candidate technical term and exclude job titles/designations/noise."""
    clean = re.sub(r"\s+", " ", term.strip(" .,:;•-()[]"))
    if not clean or len(clean) < 2 or len(clean) > 40:
        return False
    low = clean.lower()
    if low in known_lower or low in _NON_SKILL_WORDS or low in _DESIGNATION_TOKENS:
        return False
    words = re.findall(r"[a-z0-9.+/#-]+", low)
    if not words or len(words) > 4:
        return False
    if any(w in _DESIGNATION_TOKENS for w in words):
        return False
    if all(w in _NON_SKILL_WORDS or w.isdigit() for w in words):
        return False
    if "@" in clean or "http" in low or ".com" in low or re.fullmatch(r"[\d.+%-]+", clean):
        return False
    if any(low.endswith(suf) for suf in ("labs", "corp", "inc", "llc", "ltd", "solutions", "technologies", "consulting", "studios")):
        return False
    if any(p.search(clean) for _, pats in _COMPILED_CATALOG for p in pats):
        return False
    return _has_noun_tag(clean)


def extract_extra_technical_terms(text: str, known_skills: Sequence[str] | None = None) -> List[str]:
    """Identify validated technical terms not present in the curated dictionary."""
    if not text or not isinstance(text, str):
        return []

    known_lower = {s.lower() for s in (known_skills or extract_skills(text))}
    candidates: List[str] = []

    for raw_line in text.replace("||", "\n").split("\n"):
        line = raw_line.strip()
        m = _SKILL_LINE_PREFIX_RE.match(line)
        if m:
            for chunk in re.split(r"[,/|•;]+", m.group(1)):
                candidates.append(chunk)

    for m in _CAMEL_OR_DOT_TECH_RE.finditer(text):
        candidates.append(m.group(0))
    for m in _TECH_ACRONYM_RE.finditer(text):
        candidates.append(m.group(0))

    seen_lower: set[str] = set()
    validated: List[str] = []
    for raw_cand in candidates:
        cleaned = re.sub(r"\s+", " ", raw_cand.strip(" .,:;•-()[]"))
        if _is_valid_candidate_skill(cleaned, known_lower):
            key = cleaned.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                validated.append(cleaned)

    return sorted(validated, key=str.lower)


RELATED_SKILL_MAP: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "Machine Learning": (
        ("Scikit-learn", "ML library experience"),
        ("XGBoost", "ML modeling library"),
        ("LightGBM", "ML modeling library"),
        ("PyTorch", "ML/DL framework"),
        ("TensorFlow", "ML/DL framework"),
        ("Deep Learning", "related ML subfield"),
    ),
    "Deep Learning": (
        ("PyTorch", "deep learning framework"),
        ("TensorFlow", "deep learning framework"),
        ("Keras", "deep learning API"),
        ("BERT", "transformer-based deep learning"),
        ("Transformers", "deep learning architecture"),
        ("Machine Learning", "broader ML background"),
    ),
    "Scikit-learn": (("Machine Learning", "general ML background"), ("XGBoost", "tabular ML toolkit")),
    "PyTorch": (("TensorFlow", "comparable DL framework"), ("Keras", "comparable DL framework"), ("Deep Learning", "general DL background")),
    "TensorFlow": (("PyTorch", "comparable DL framework"), ("Keras", "high-level TensorFlow API"), ("Deep Learning", "general DL background")),
    "SQL": (("PostgreSQL", "SQL-based RDBMS"), ("MySQL", "SQL-based RDBMS"), ("SQLite", "SQL database"), ("BigQuery", "SQL cloud warehouse")),
    "PostgreSQL": (("MySQL", "comparable relational SQL DB"), ("SQLite", "relational SQL DB"), ("SQL", "core SQL query skill")),
    "MySQL": (("PostgreSQL", "comparable relational SQL DB"), ("SQLite", "relational SQL DB"), ("SQL", "core SQL query skill")),
    "AWS": (("Azure", "comparable cloud platform"), ("GCP", "comparable cloud platform"), ("EKS", "AWS Kubernetes service")),
    "Azure": (("AWS", "comparable cloud platform"), ("GCP", "comparable cloud platform")),
    "GCP": (("AWS", "comparable cloud platform"), ("Azure", "comparable cloud platform")),
    "Docker": (("Kubernetes", "container orchestration"), ("CI/CD", "containerized deployment workflow")),
    "Kubernetes": (("Docker", "containerization foundation"), ("EKS", "managed Kubernetes"), ("GKE", "managed Kubernetes")),
    "REST APIs": (("FastAPI", "Python REST API framework"), ("Flask", "Python API framework"), ("Django", "web backend framework"), ("Express.js", "Node.js API framework"), ("Spring Boot", "Java REST framework")),
    "FastAPI": (("Flask", "comparable Python web framework"), ("Django", "Python web framework"), ("REST APIs", "API design skill")),
    "Flask": (("FastAPI", "comparable Python web framework"), ("Django", "Python web framework"), ("REST APIs", "API design skill")),
    "Django": (("FastAPI", "Python web framework"), ("Flask", "Python web framework"), ("REST APIs", "API design skill")),
    "Next.js": (("React", "React core library"), ("TypeScript", "typed frontend stack"), ("JavaScript", "frontend language")),
    "React": (("Angular", "frontend SPA framework"), ("Vue.js", "frontend SPA framework"), ("Next.js", "React meta-framework"), ("JavaScript", "core frontend language")),
    "Angular": (("React", "frontend SPA framework"), ("Vue.js", "frontend SPA framework"), ("TypeScript", "Angular primary language")),
    "Vue.js": (("React", "frontend SPA framework"), ("Angular", "frontend SPA framework"), ("JavaScript", "core frontend language")),
    "JavaScript": (("TypeScript", "typed JavaScript superset"), ("React", "JS UI framework"), ("Node.js", "server-side JS runtime")),
    "TypeScript": (("JavaScript", "base JS language"), ("Angular", "TypeScript framework")),
    "Data Analysis": (("Pandas", "Python data analysis"), ("SQL", "data querying"), ("Power BI", "BI analytics"), ("Tableau", "BI analytics"), ("Excel", "spreadsheet analysis")),
    "Data Visualization": (("Matplotlib", "Python plotting"), ("Seaborn", "statistical visualization"), ("Power BI", "BI dashboards"), ("Tableau", "BI dashboards")),
    "Power BI": (("Tableau", "comparable BI visualization tool"), ("Looker", "BI analytics platform"), ("Excel", "spreadsheet reporting")),
    "Tableau": (("Power BI", "comparable BI visualization tool"), ("Looker", "BI analytics platform"), ("Matplotlib", "Python visualization")),
    "NLP": (("BERT", "NLP transformer model"), ("Transformers", "NLP architecture"), ("Machine Learning", "related ML foundation")),
    "Statistics": (("Hypothesis Testing", "statistical inference"), ("A/B Testing", "experimental statistics")),
    "CI/CD": (("GitHub Actions", "CI/CD automation tool"), ("Jenkins", "CI/CD automation tool"), ("GitLab CI", "CI/CD automation tool")),
    "GitHub Actions": (("CI/CD", "CI/CD pipeline concept"), ("Jenkins", "comparable CI/CD tool"), ("GitLab CI", "comparable CI/CD tool")),
    "Jenkins": (("CI/CD", "CI/CD pipeline concept"), ("GitHub Actions", "comparable CI/CD tool")),
}


@dataclass(frozen=True)
class PartialSkillMatch:
    """Represents a related or equivalent skill pair between Resume and JD."""

    jd_skill: str
    resume_skill: str
    relationship: str


def find_partial_skill_matches(
    resume_skills: Sequence[str],
    missing_required_skills: Sequence[str],
    extra_resume_terms: Sequence[str] = (),
    extra_jd_terms: Sequence[str] = (),
) -> List[PartialSkillMatch]:
    """Identify related or equivalent skills without counting them as exact matches."""
    resume_set = set(resume_skills)
    matches: List[PartialSkillMatch] = []
    seen_jd: set[str] = set()

    for jd_sk in missing_required_skills:
        for rel_sk, reason in RELATED_SKILL_MAP.get(jd_sk, ()):
            if rel_sk in resume_set and jd_sk not in seen_jd:
                matches.append(PartialSkillMatch(jd_skill=jd_sk, resume_skill=rel_sk, relationship=reason))
                seen_jd.add(jd_sk)
                break

    resume_all_norm = {re.sub(r"[^a-z0-9]", "", s.lower()): s for s in list(resume_skills) + list(extra_resume_terms)}
    for extra_jd in extra_jd_terms:
        if extra_jd in seen_jd:
            continue
        norm_jd = re.sub(r"[^a-z0-9]", "", extra_jd.lower())
        if len(norm_jd) >= 3 and norm_jd in resume_all_norm:
            res_orig = resume_all_norm[norm_jd]
            if res_orig.lower() != extra_jd.lower():
                matches.append(
                    PartialSkillMatch(
                        jd_skill=extra_jd,
                        resume_skill=res_orig,
                        relationship="equivalent spelling/formatting",
                    )
                )
                seen_jd.add(extra_jd)

    return matches
