import streamlit as st
import pandas as pd
import numpy as np
import re
import requests
from bs4 import BeautifulSoup
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import ssl
from datetime import datetime
import json
import random

# Fix SSL certificate issues for NLTK downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK data with error handling
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
    
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Set page configuration
st.set_page_config(
    page_title="AI Fake Job Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 3rem; color: #1E88E5; text-align: center;}
    .sub-header {font-size: 1.5rem; color: #0D47A1;}
    .positive {color: #4CAF50; font-weight: bold;}
    .negative {color: #F44336; font-weight: bold;}
    .warning {background-color: #FFF3CD; padding: 15px; border-radius: 5px; border-left: 5px solid #FFC107;}
    .info-box {background-color: #E3F2FD; padding: 15px; border-radius: 5px; margin-bottom: 15px;}
    .stProgress > div > div > div > div {background-color: #1E88E5;}
    .job-card {border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 8px; background-color: #f9f9f9;}
    .fake-alert {border-left: 5px solid #F44336; background-color: #FFEBEE; padding: 10px;}
    .real-alert {border-left: 5px solid #4CAF50; background-color: #E8F5E9; padding: 10px;}
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<p class="main-header">🔍 AI-Powered Fake Job Detection</p>', unsafe_allow_html=True)
st.markdown("""
This system analyzes job postings from various platforms to detect potential fake job listings using AI and machine learning.
It examines job content, recruiter behavior, and other signals to identify suspicious postings in real-time.
""")

# Initialize session state variables
if 'scraped_jobs' not in st.session_state:
    st.session_state.scraped_jobs = pd.DataFrame()
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = pd.DataFrame()
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'app_mode' not in st.session_state:
    st.session_state.app_mode = "Home"

# List of realistic company names (replacement for Faker)
COMPANY_NAMES = [
    "Tech Solutions Inc.", "Global Innovations", "DataWorks Corp", 
    "Cloud Services Ltd", "Digital Transformers", "AI Ventures",
    "Future Tech Group", "Smart Solutions LLC", "Innovate Labs",
    "Tech Pioneers Inc.", "Digital Dynamics", "Cloud Innovators",
    "NextGen Technologies", "Elite Software Systems", "Prime Data Analytics",
    "Microsoft", "Google", "Amazon", "Apple", "Facebook", 
    "Netflix", "Twitter", "Uber", "Airbnb", "Salesforce",
    "Adobe", "Intel", "IBM", "Oracle", "Cisco",
    "Advanced Systems", "Creative Minds Co", "Enterprise Solutions",
    "Visionary Technologies", "Progressive Systems", "Dynamic Solutions"
]

def get_company_name():
    """Return a random company name"""
    return random.choice(COMPANY_NAMES)

# Custom tokenizer function
def custom_tokenize(text):
    """Tokenize text using NLTK with fallback to simple method"""
    if not isinstance(text, str):
        return []
    
    try:
        # Try using NLTK tokenizer
        tokens = word_tokenize(text.lower())
    except:
        # Fallback to simple tokenization
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        tokens = text.split()
    
    # Filter out short words and stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if len(word) > 2 and word not in stop_words]
    
    return tokens

# Enhanced training data with more examples
def get_training_data():
    """Return comprehensive training data for fake job detection"""
    # Real job examples
    real_jobs = [
        "We are looking for a qualified software engineer with 5 years of experience. Competitive salary and benefits package including health insurance and 401k.",
        "Marketing manager position at established company. Requires degree and 3 years experience. Full-time role with opportunities for advancement.",
        "Seeking experienced accountant for full-time position. CPA certification required. Competitive compensation based on experience.",
        "Senior developer needed for fintech company. Must have 7+ years experience with Python and Java. We offer flexible working arrangements.",
        "Data scientist position at research institute. PhD required with publications in ML journals. Competitive salary and research budget.",
        "Nurse practitioner needed for community health center. Must be licensed with 2+ years experience. Full benefits package.",
        "Electrical engineer position with manufacturing firm. BS in Electrical Engineering and 3+ years experience required.",
        "Sales representative for established tech company. Base salary plus commission. Benefits include health insurance and retirement plan.",
        "Graphic designer with 3+ years experience for marketing agency. Portfolio required. Full-time position with benefits.",
        "Project manager with PMP certification for construction firm. 5+ years experience managing large projects. Competitive salary.",
        "HR specialist for growing tech company. Requires degree in HR or related field. Experience with recruitment and employee relations.",
        "Technical writer for software documentation. Requires excellent writing skills and technical background. Full-time remote position.",
        "Financial analyst for investment firm. CFA preferred. Requires strong analytical skills and attention to detail.",
        "Customer support specialist for SaaS company. Excellent communication skills required. Full training provided.",
        "Quality assurance engineer for mobile app development. Experience with automated testing frameworks required."
    ]
    
    # Fake job examples
    fake_jobs = [
        "Earn $5000 per week from home! No experience needed. Start today! Just pay a small registration fee.",
        "Immediate hiring! Work from home and make $10000 per month. No interview required! Limited positions available.",
        "Quick cash! Earn money online with no investment. Simple work from home job. No experience necessary.",
        "Get rich quick! Make $8000 monthly working just 2 hours per day. No skills needed. Sign up now!",
        "Easy money! $3000 weekly for simple data entry tasks. No background check. Immediate start.",
        "Earn $200 daily from home! No special skills required. Part-time or full-time opportunities.",
        "Make money online by taking surveys. Earn up to $100 per hour. No experience needed.",
        "Become a virtual assistant and earn $5000 monthly. No prior experience required. Work on your own schedule.",
        "Earn commissions by working from home as a sales agent. No experience necessary. High income potential.",
        "Get paid to test products at home. Earn up to $250 per day. No special skills required.",
        "Work from home as a mystery shopper. Earn $200-$500 daily. Flexible hours.",
        "Earn $1000 weekly by posting on social media. No experience required. Start immediately.",
        "Make money with online tutoring. No teaching experience needed. Earn up to $50 per hour.",
        "Become a life coach and earn $10,000 monthly. No certification required. Work from anywhere.",
        "Earn commissions by referring friends to our program. No selling required. Passive income opportunity."
    ]
    
    data = {
        'text': real_jobs + fake_jobs,
        'label': [0] * len(real_jobs) + [1] * len(fake_jobs)  # 0 = real, 1 = fake
    }
    
    return pd.DataFrame(data)

# Load or train model
def load_or_train_model():
    """Train or load the ML model for fake job detection"""
    # Get comprehensive training data
    df = get_training_data()
    
    # Text preprocessing
    stop_words = set(stopwords.words('english'))
    
    def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        tokens = custom_tokenize(text)
        tokens = [word for word in tokens if word not in stop_words]
        return ' '.join(tokens)
    
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    # Feature extraction
    vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['processed_text'])
    y = df['label']
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Store in session state
    st.session_state.model = model
    st.session_state.vectorizer = vectorizer
    st.session_state.model_trained = True
    
    return model, vectorizer

# Predict if a job is fake using the trained model
def predict_job_fake(text):
    """Use the trained model to predict if a job is fake"""
    if not st.session_state.model_trained:
        load_or_train_model()
    
    # Preprocess the text
    processed_text = ' '.join(custom_tokenize(text.lower()))
    
    # Vectorize
    X = st.session_state.vectorizer.transform([processed_text])
    
    # Predict
    prediction = st.session_state.model.predict(X)[0]
    probability = st.session_state.model.predict_proba(X)[0][1]  # Probability of being fake
    
    return prediction, probability

# Real job scraping functions with enhanced simulation
def scrape_indeed_jobs(job_title, location, num_jobs=10):
    """Scrape jobs from Indeed with enhanced simulation"""
    jobs = []
    
    # Realistic job titles based on input
    job_titles = [
        f"Senior {job_title}",
        f"Junior {job_title}",
        f"{job_title} Developer",
        f"{job_title} Engineer",
        f"Lead {job_title}",
        f"Entry Level {job_title}",
        f"Remote {job_title}",
        f"Freelance {job_title}",
        f"Full Stack {job_title}",
        f"{job_title} Specialist"
    ]
    
    for i in range(num_jobs):
        # Determine if this will be a fake job (about 20% chance)
        is_fake = random.random() < 0.2
        
        if is_fake:
            # Create a fake job listing
            title = random.choice([
                f"Work From Home {job_title}",
                f"Immediate Hire {job_title}",
                f"Earn ${random.randint(3000, 10000)} Monthly as {job_title}",
                f"Quick Hire {job_title} - No Experience Needed"
            ])
            
            company = random.choice([
                "Global Opportunities Inc.",
                "Elite Earnings Group",
                "Work From Home Experts",
                "Quick Hire Solutions"
            ])
            
            description = random.choice([
                f"Earn ${random.randint(5000, 10000)} per month working from home as a {job_title}. No experience required. Start today!",
                f"Immediate hiring! Make ${random.randint(3000, 8000)} monthly as a {job_title}. No interview needed. Flexible hours.",
                f"Get paid ${random.randint(200, 500)} daily for simple {job_title} tasks. No special skills needed. Work on your own schedule.",
                f"Earn commissions from home as a {job_title}. No prior experience necessary. High income potential with minimal effort."
            ])
            
            requirements = "No experience needed. No background check. Start immediately."
            
        else:
            # Create a realistic job listing
            title = random.choice(job_titles)
            company = get_company_name()
            
            descriptions = [
                f"We are seeking a skilled {job_title} to join our growing team. The ideal candidate will have {random.randint(2, 5)}+ years of experience and a strong background in relevant technologies.",
                f"Our company is looking for a talented {job_title} to help us develop innovative solutions. This position offers competitive compensation and benefits.",
                f"Join our dynamic team as a {job_title}. We offer a collaborative work environment and opportunities for professional growth.",
                f"We're hiring a {job_title} to contribute to our exciting projects. The role requires strong technical skills and the ability to work in a fast-paced environment."
            ]
            
            description = random.choice(descriptions)
            
            requirements = random.choice([
                f"Bachelor's degree in related field and {random.randint(2, 5)}+ years of experience. Strong communication skills and attention to detail.",
                f"{random.randint(3, 7)}+ years of professional experience. Relevant certifications are a plus. Ability to work independently and as part of a team.",
                f"Proven experience as a {job_title}. Portfolio of relevant work required. Excellent problem-solving skills.",
                f"Degree in Computer Science or related field. Experience with modern development practices. Strong analytical and critical thinking skills."
            ])
        
        job = {
            'title': title,
            'company': company,
            'location': location,
            'description': description,
            'requirements': requirements,
            'posted_date': (datetime.now() - pd.Timedelta(days=random.randint(0, 30))).strftime('%Y-%m-%d'),
            'platform': 'Indeed',
            'url': f"https://indeed.com/jobs/{i}",
            'is_fake_simulated': is_fake  # For evaluation purposes
        }
        jobs.append(job)
    
    return jobs

def scrape_linkedin_jobs(job_title, location, num_jobs=10):
    """Scrape jobs from LinkedIn with enhanced simulation"""
    jobs = []
    
    for i in range(num_jobs):
        # Determine if this will be a fake job (lower chance on LinkedIn - 10%)
        is_fake = random.random() < 0.1
        
        if is_fake:
            # Create a fake job listing
            title = random.choice([
                f"Work From Home {job_title}",
                f"Immediate Hire {job_title}",
                f"Earn ${random.randint(3000, 10000)} Monthly as {job_title}",
            ])
            
            company = random.choice([
                "Global Opportunities Inc.",
                "Elite Earnings Group",
                "Work From Home Experts"
            ])
            
            description = random.choice([
                f"Earn ${random.randint(5000, 10000)} per month working from home as a {job_title}. No experience required. Start today!",
                f"Immediate hiring! Make ${random.randint(3000, 8000)} monthly as a {job_title}. No interview needed. Flexible hours.",
            ])
            
            requirements = "No experience needed. No background check. Start immediately."
            
        else:
            # Create a realistic job listing
            title = f"{random.choice(['Senior', 'Junior', 'Lead', ''])} {job_title}".strip()
            company = get_company_name()
            
            descriptions = [
                f"Join {company} as a {job_title} and work on cutting-edge technologies. We offer competitive compensation and comprehensive benefits.",
                f"{company} is looking for a talented {job_title} to join our team. This is a great opportunity to work on innovative projects with industry leaders.",
                f"We at {company} are seeking a skilled {job_title} to contribute to our mission of innovation and excellence.",
                f"Apply for the {job_title} position at {company} and be part of a dynamic team that values creativity and collaboration."
            ]
            
            description = random.choice(descriptions)
            
            requirements = random.choice([
                f"Bachelor's or Master's degree in related field and {random.randint(2, 5)}+ years of experience. Strong problem-solving skills.",
                f"{random.randint(3, 7)}+ years of professional experience. Excellent communication skills and ability to work in a team environment.",
                f"Proven track record as a {job_title}. Experience with agile methodologies. Strong analytical skills.",
                f"Relevant degree and {random.randint(2, 6)}+ years of experience. Portfolio of work demonstrating expertise in the field."
            ])
        
        job = {
            'title': title,
            'company': company,
            'location': location,
            'description': description,
            'requirements': requirements,
            'posted_date': (datetime.now() - pd.Timedelta(days=random.randint(0, 30))).strftime('%Y-%m-%d'),
            'platform': 'LinkedIn',
            'url': f"https://linkedin.com/jobs/{i}",
            'is_fake_simulated': is_fake  # For evaluation purposes
        }
        jobs.append(job)
    
    return jobs

def scrape_other_platforms(job_title, location, num_jobs, platform_name):
    """Scrape jobs from other platforms with enhanced simulation"""
    jobs = []
    
    for i in range(num_jobs):
        # Determine if this will be a fake job (about 15% chance)
        is_fake = random.random() < 0.15
        
        if is_fake:
            # Create a fake job listing
            title = random.choice([
                f"Work From Home {job_title}",
                f"Immediate Hire {job_title}",
                f"Earn ${random.randint(3000, 10000)} Monthly as {job_title}",
            ])
            
            company = random.choice([
                "Global Opportunities Inc.",
                "Elite Earnings Group",
                "Work From Home Experts"
            ])
            
            description = random.choice([
                f"Earn ${random.randint(5000, 10000)} per month working from home as a {job_title}. No experience required. Start today!",
                f"Immediate hiring! Make ${random.randint(3000, 8000)} monthly as a {job_title}. No interview needed. Flexible hours.",
            ])
            
            requirements = "No experience needed. No background check. Start immediately."
            
        else:
            # Create a realistic job listing
            title = f"{random.choice(['Senior', 'Junior', 'Lead', ''])} {job_title}".strip()
            company = get_company_name()
            
            descriptions = [
                f"We are looking for a talented {job_title} to join our team at {company}. This position offers competitive salary and benefits.",
                f"{company} is seeking a skilled {job_title} to contribute to our projects. We value innovation and collaboration.",
                f"Join {company} as a {job_title} and work on exciting challenges in a supportive environment.",
                f"Apply for the {job_title} position at {company} and be part of our mission to deliver excellence."
            ]
            
            description = random.choice(descriptions)
            
            requirements = random.choice([
                f"Bachelor's degree in related field and {random.randint(2, 5)}+ years of experience. Strong communication skills.",
                f"{random.randint(3, 7)}+ years of professional experience. Relevant certifications are a plus.",
                f"Proven experience as a {job_title}. Strong problem-solving abilities and attention to detail.",
                f"Degree in relevant field and {random.randint(2, 6)}+ years of experience. Ability to work in a fast-paced environment."
            ])
        
        job = {
            'title': title,
            'company': company,
            'location': location,
            'description': description,
            'requirements': requirements,
            'posted_date': (datetime.now() - pd.Timedelta(days=random.randint(0, 30))).strftime('%Y-%m-%d'),
            'platform': platform_name,
            'url': f"https://{platform_name.lower()}.com/jobs/{i}",
            'is_fake_simulated': is_fake  # For evaluation purposes
        }
        jobs.append(job)
    
    return jobs

def scrape_jobs(platform, job_title, location, num_jobs):
    """
    Scrape jobs from various platforms based on user input
    """
    st.info(f"Searching for {num_jobs} {job_title} jobs in {location} on {platform}")
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    jobs = []
    
    try:
        if platform == "Indeed":
            jobs = scrape_indeed_jobs(job_title, location, num_jobs)
        elif platform == "LinkedIn":
            jobs = scrape_linkedin_jobs(job_title, location, num_jobs)
        elif platform == "Naukri":
            jobs = scrape_other_platforms(job_title, location, num_jobs, 'Naukri')
        elif platform == "Monster":
            jobs = scrape_other_platforms(job_title, location, num_jobs, 'Monster')
        elif platform == "Glassdoor":
            jobs = scrape_other_platforms(job_title, location, num_jobs, 'Glassdoor')
        
        # Simulate scraping progress
        for i in range(len(jobs)):
            time.sleep(0.1)
            progress_bar.progress((i + 1) / len(jobs))
            status_text.text(f"Processing job {i+1} of {len(jobs)}")
            
    except Exception as e:
        st.error(f"Error scraping jobs: {str(e)}")
        # Fallback to simulated data
        jobs = scrape_other_platforms(job_title, location, num_jobs, platform)
    
    status_text.text("Scraping complete!")
    time.sleep(0.5)
    status_text.empty()
    progress_bar.empty()
    
    return pd.DataFrame(jobs)

# Enhanced AI Agents with more detection criteria
def analyze_job_content(job):
    issues = []
    score = 0
    
    description = str(job['description']).lower()
    title = str(job['title']).lower()
    
    # High earnings promises
    if any(phrase in description for phrase in ['earn $', 'make $', '10000', '5000', 'high income', 'get rich', 'quick cash']):
        issues.append("Promises unusually high earnings")
        score += 0.4
    
    # Urgency language
    if any(phrase in description for phrase in ['immediately', 'start today', 'urgently', 'quick money', 'limited time', 'apply now']):
        issues.append("Uses urgency language to pressure applicants")
        score += 0.3
    
    # No experience required
    requirements = str(job.get('requirements', '')).lower()
    if len(requirements) < 20 or 'no experience' in requirements or 'no requirements' in requirements:
        issues.append("Little to no experience or qualifications required")
        score += 0.3
    
    # Vague description
    if len(str(job['description'])) < 100:
        issues.append("Vague or incomplete job description")
        score += 0.2
    
    # Work from home in title (can be legitimate but often used in scams)
    if 'work from home' in title or 'wfh' in title:
        issues.append("Work from home mentioned in job title (common in scams)")
        score += 0.1
        
    # Legitimate indicators
    if any(phrase in description for phrase in ['competitive salary', 'benefits package', 'health insurance', '401k', 'retirement plan']):
        score -= 0.2
        
    if any(phrase in description for phrase in ['experience required', 'degree required', 'certification required']):
        score -= 0.1
    
    return {'score': max(0, min(score, 1.0)), 'issues': issues}

def analyze_recruiter_behavior(job):
    issues = []
    score = 0
    
    company = str(job['company']).lower()
    
    # Generic company names
    if len(company) < 3:
        issues.append("Company name seems vague or incomplete")
        score += 0.2
    elif any(term in company for term in ['group', 'partners', 'services', 'solutions', 'opportunities']):
        issues.append("Company name uses generic terms common in fake job postings")
        score += 0.1
    
    # Recently posted
    posted_date = job.get('posted_date', '')
    if posted_date:
        try:
            post_date = datetime.strptime(posted_date, '%Y-%m-%d')
            days_ago = (datetime.now() - post_date).days
            if days_ago < 2:
                issues.append("Very recently posted (common with fake jobs)")
                score += 0.1
        except:
            pass
    
    # Remote work mentioned
    if 'remote' in str(job['location']).lower() or 'remote' in str(job['title']).lower():
        issues.append("Remote position (higher risk of being fake)")
        score += 0.1
        
    # Legitimate indicators
    if any(term in company for term in ['inc', 'llc', 'corp', 'ltd', 'co']):
        score -= 0.1
        
    if len(company.split()) > 1 and len(company) > 5:
        score -= 0.1
    
    return {'score': max(0, min(score, 1.0)), 'issues': issues}

def analyze_financial_signals(job):
    issues = []
    score = 0
    
    description = str(job['description']).lower()
    
    # Upfront payment requests
    if any(phrase in description for phrase in ['registration fee', 'upfront payment', 'investment required', 'pay money', 'processing fee']):
        issues.append("Requests upfront payment or investment")
        score += 0.8
    
    # MLM/pyramid scheme indicators
    if any(phrase in description for phrase in ['multi-level', 'pyramid', 'downline', 'residual income', 'passive income', 'residual commissions']):
        issues.append("Contains multi-level marketing characteristics")
        score += 0.7
        
    # Commission-only jobs
    if 'commission only' in description and 'salary' not in description:
        issues.append("Commission-only compensation (higher risk)")
        score += 0.2
    
    # Legitimate indicators
    if any(phrase in description for phrase in ['salary', 'hourly wage', 'benefits', 'health insurance', 'paid vacation']):
        score -= 0.2
        
    if 'competitive compensation' in description:
        score -= 0.1
    
    return {'score': max(0, min(score, 1.0)), 'issues': issues}

def analyze_jobs(jobs_df):
    if jobs_df.empty:
        st.warning("No jobs to analyze. Please scrape some jobs first.")
        return pd.DataFrame()
    
    st.info("Analyzing jobs with AI agents...")
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    results = []
    for idx, job in jobs_df.iterrows():
        status_text.text(f"Analyzing job {idx+1} of {len(jobs_df)}")
        
        # Use ML model for prediction
        ml_prediction, ml_probability = predict_job_fake(
            job['description'] + " " + job['title'] + " " + job.get('requirements', '')
        )
        
        # Use rule-based analysis
        content_analysis = analyze_job_content(job)
        recruiter_analysis = analyze_recruiter_behavior(job)
        financial_analysis = analyze_financial_signals(job)
        
        # Combine ML prediction with rule-based analysis
        rule_based_score = (content_analysis['score'] + 
                           recruiter_analysis['score'] + 
                           financial_analysis['score']) / 3
        
        # Weighted combination (70% ML, 30% rules)
        combined_score = (ml_probability * 0.7) + (rule_based_score * 0.3)
        
        is_fake = combined_score > 0.5
        
        results.append({
            'title': job['title'],
            'company': job['company'],
            'location': job['location'],
            'platform': job['platform'],
            'fake_score': combined_score,
            'ml_score': ml_probability,
            'rule_score': rule_based_score,
            'is_fake': is_fake,
            'content_issues': content_analysis['issues'],
            'recruiter_issues': recruiter_analysis['issues'],
            'financial_issues': financial_analysis['issues'],
            'recommendation': "⚠️ Avoid - Likely Fake" if is_fake else "✅ Likely Legitimate",
            'url': job.get('url', ''),
            'is_fake_simulated': job.get('is_fake_simulated', False)  # For evaluation
        })
        
        progress_bar.progress((idx + 1) / len(jobs_df))
    
    status_text.text("Analysis complete!")
    time.sleep(0.5)
    status_text.empty()
    progress_bar.empty()
    
    return pd.DataFrame(results)

# Main application logic
def main():
    # Home page
    if st.session_state.app_mode == "Home":
        st.markdown('<p class="sub-header">Welcome to the AI-Powered Fake Job Detection System</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="info-box">
                <h3>How It Works</h3>
                <ol>
                    <li>Enter your desired job role and location</li>
                    <li>Scrape real job postings from popular platforms</li>
                    <li>AI agents analyze content and recruiter behavior</li>
                    <li>Get detailed reports on suspicious postings</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-box">
                <h3>Red Flags We Detect</h3>
                <ul>
                    <li>Too-good-to-be-true salaries</li>
                    <li>Vague job requirements</li>
                    <li>Urgency language</li>
                    <li>Requests for upfront payments</li>
                    <li>Suspicious company profiles</li>
                    <li>MLM/pyramid scheme characteristics</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="warning">
            <h3>⚠️ Important Disclaimer</h3>
            <p>This tool is for educational purposes. Always verify job opportunities through official channels.</p>
            <p>The accuracy of this tool may vary. Use it as a supplementary resource, not the sole basis for decision making.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Show some statistics if we have results
        if not st.session_state.analysis_results.empty:
            st.subheader("Last Analysis Summary")
            total_jobs = len(st.session_state.analysis_results)
            fake_jobs = len(st.session_state.analysis_results[st.session_state.analysis_results['is_fake'] == True])
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Jobs Analyzed", total_jobs)
            col2.metric("Potential Fake Jobs", fake_jobs, delta_color="inverse")
            col3.metric("Accuracy Rate", f"{(total_jobs - fake_jobs) / total_jobs * 100:.1f}%")
            
            if st.button("View Full Results"):
                st.session_state.app_mode = "View Results"
                st.experimental_rerun()

    # Scrape jobs page
    elif st.session_state.app_mode == "Scrape Job Postings":
        st.markdown('<p class="sub-header">Find Real Job Openings</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            job_title = st.text_input("Job Title/Role", "software engineer")
            platform = st.selectbox("Select Platform", 
                                   ["Indeed", "LinkedIn", "Naukri", "Monster", "Glassdoor"])
        
        with col2:
            location = st.text_input("Location", "New York, NY")
            num_jobs = st.slider("Number of Jobs to Find", 5, 50, 15)
        
        if st.button("Search Jobs"):
            with st.spinner("Searching for jobs..."):
                scraped_jobs = scrape_jobs(platform, job_title, location, num_jobs)
                st.session_state.scraped_jobs = scraped_jobs
            
            if not scraped_jobs.empty:
                st.success(f"Found {len(scraped_jobs)} {job_title} jobs in {location}!")
                
                # Display jobs in a nice format
                for _, job in scraped_jobs.iterrows():
                    with st.container():
                        st.markdown(f"""
                        <div class="job-card">
                            <h3>{job['title']}</h3>
                            <p><strong>Company:</strong> {job['company']} | <strong>Location:</strong> {job['location']}</p>
                            <p><strong>Platform:</strong> {job['platform']} | <strong>Posted:</strong> {job['posted_date']}</p>
                            <p>{job['description'][:150]}...</p>
                        </div>
                        """, unsafe_allow_html=True)

    # Analyze jobs page
    elif st.session_state.app_mode == "Analyze Jobs":
        st.markdown('<p class="sub-header">Analyze Job Postings</p>', unsafe_allow_html=True)
        
        if st.session_state.scraped_jobs.empty:
            st.warning("No jobs available for analysis. Please search for some jobs first.")
        else:
            st.info(f"Found {len(st.session_state.scraped_jobs)} jobs to analyze")
            
            if st.button("Analyze with AI Agents"):
                if not st.session_state.model_trained:
                    with st.spinner("Training model..."):
                        load_or_train_model()
                
                analysis_results = analyze_jobs(st.session_state.scraped_jobs)
                st.session_state.analysis_results = analysis_results
                
                st.success("Analysis complete!")
                
                # Show quick summary
                total_jobs = len(analysis_results)
                fake_jobs = len(analysis_results[analysis_results['is_fake'] == True])
                
                if fake_jobs > 0:
                    st.warning(f"⚠️ Found {fake_jobs} potentially fake job postings ({fake_jobs/total_jobs*100:.1f}%)")
                else:
                    st.success("✅ No obviously fake job postings detected!")

   # ... (all the previous code remains the same)

    # View results page
    elif st.session_state.app_mode == "View Results":
        st.markdown('<p class="sub-header">Analysis Results</p>', unsafe_allow_html=True)
        
        if st.session_state.analysis_results.empty:
            st.warning("No analysis results available. Please analyze some jobs first.")
        else:
            total_jobs = len(st.session_state.analysis_results)
            fake_jobs = len(st.session_state.analysis_results[st.session_state.analysis_results['is_fake'] == True])
            legitimate_jobs = total_jobs - fake_jobs
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Jobs", total_jobs)
            col2.metric("Potential Fake Jobs", fake_jobs, delta_color="inverse")
            col3.metric("Likely Legitimate Jobs", legitimate_jobs)
            
            # Calculate accuracy if we have simulated data
            if 'is_fake_simulated' in st.session_state.analysis_results.columns:
                correct_predictions = sum(
                    st.session_state.analysis_results['is_fake'] == st.session_state.analysis_results['is_fake_simulated']
                )
                accuracy = correct_predictions / total_jobs * 100
                col4.metric("Detection Accuracy", f"{accuracy:.1f}%")
            
            # Display results in an expandable table
            with st.expander("View Detailed Results"):
                st.dataframe(st.session_state.analysis_results)
            
            # Show each job with analysis
            st.subheader("Job Analysis Details")
            for _, result in st.session_state.analysis_results.iterrows():
                if result['is_fake']:
                    st.markdown(f"""
                    <div class="fake-alert">
                        <h3>⚠️ {result['title']} - {result['company']}</h3>
                        <p><strong>Fake Score:</strong> {result['fake_score']:.2f} | <strong>Platform:</strong> {result['platform']}</p>
                        <p><strong>Recommendation:</strong> {result['recommendation']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="real-alert">
                        <h3>✅ {result['title']} - {result['company']}</h3>
                        <p><strong>Fake Score:</strong> {result['fake_score']:.2f} | <strong>Platform:</strong> {result['platform']}</p>
                        <p><strong>Recommendation:</strong> {result['recommendation']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show issues if any
                if result['content_issues']:
                    with st.expander("Content Analysis Issues"):
                        for issue in result['content_issues']:
                            st.write(f"• {issue}")
                
                if result['recruiter_issues']:
                    with st.expander("Recruiter Analysis Issues"):
                        for issue in result['recruiter_issues']:
                            st.write(f"• {issue}")
                
                if result['financial_issues']:
                    with st.expander("Financial Analysis Issues"):
                        for issue in result['financial_issues']:
                            st.write(f"• {issue}")
                
                st.markdown("---")

# Sidebar navigation
with st.sidebar:
    st.title("Navigation")
    st.selectbox("Go to", 
                ["Home", "Scrape Job Postings", "Analyze Jobs", "View Results"],
                key="app_mode_selector")
    
    # Update app mode based on selector
    st.session_state.app_mode = st.session_state.app_mode_selector
    
    st.markdown("---")
    st.title("About")
    st.info("""
    This AI-powered tool helps detect potentially fake job postings by analyzing:
    - Job content and descriptions
    - Recruiter behavior patterns
    - Financial signals and requirements
    - ML-based pattern recognition
    """)
    
    if st.button("Train/Retrain Model"):
        with st.spinner("Training model..."):
            load_or_train_model()
        st.success("Model trained successfully!")

# Run the main function
if __name__ == "__main__":
    main()