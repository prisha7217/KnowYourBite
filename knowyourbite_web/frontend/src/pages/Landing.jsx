import { Link } from 'react-router-dom'
import './Landing.css'

const FEATURES = [
    {
        title: 'Regulatory Engine',
        desc: 'Multi-source consensus scoring with semantic rules to accurately identify food categories from ingredients.',
    },
    {
        title: 'FSSAI Compliance',
        desc: '9,800+ regulation entries mapping INS additives to permitted levels across 270 food categories.',
    },
    {
        title: 'AI Explainer',
        desc: 'Optional SLM-powered explanations for dietary classification and regulatory insights using Microsoft Phi-2.',
    },
    {
        title: 'OCR Pipeline',
        desc: 'PaddleOCR with perspective correction and fuzzy post-processing for real-world food label scanning.',
    },
    {
        title: 'INS Database',
        desc: '600+ food additives with names, functional classes, descriptions, and regulatory context.',
    },
    {
        title: 'Smart Limits',
        desc: 'Dominance hierarchy, carry-over detection, and parent INS resolution for precise limit lookup.',
    },
]

export default function Landing() {
    return (
        <div className="landing">
            {/* Background blobs */}
            <div className="landing__blob landing__blob--1" />
            <div className="landing__blob landing__blob--2" />

            {/* Hero */}
            <section className="landing__hero container">
                <div className="landing__hero-content animate-fade-in-up">
                    <span className="landing__badge badge badge--info">Semester 6 Project</span>
                    <h1 className="landing__title">
                        Know What's In<br />
                        <span className="landing__title-accent">Your Food</span>
                    </h1>
                    <p className="landing__subtitle">
                        An intelligent food additive regulatory compliance checker built on FSSAI datasets,
                        consensus scoring algorithms, and semantic rule engines — ensuring every bite is safe.
                    </p>
                    <div className="landing__cta">
                        <Link to="/analyze" className="btn btn-primary">
                            Try the Analyzer
                        </Link>
                        <Link to="/about" className="btn btn-secondary">
                            Learn More
                        </Link>
                    </div>
                </div>

                <div className="landing__hero-visual animate-fade-in">
                    <div className="landing__hero-card glass-card">
                        <div className="landing__demo-header">
                            <span className="landing__demo-dot" style={{ background: '#ff5f56' }} />
                            <span className="landing__demo-dot" style={{ background: '#ffbd2e' }} />
                            <span className="landing__demo-dot" style={{ background: '#27c93f' }} />
                        </div>
                        <div className="landing__demo-body">
                            <p className="landing__demo-label">Product</p>
                            <p className="landing__demo-value">Strawberry Milk Shake</p>
                            <p className="landing__demo-label" style={{ marginTop: 12 }}>Detected</p>
                            <div className="landing__demo-tags">
                                <span className="badge badge--info">INS 407</span>
                                <span className="badge badge--info">INS 471</span>
                                <span className="badge badge--info">INS 120</span>
                            </div>
                            <p className="landing__demo-label" style={{ marginTop: 12 }}>Category</p>
                            <p className="landing__demo-value" style={{ fontSize: '0.85rem' }}>1.1.2 – Dairy Based Drinks</p>
                            <div style={{ marginTop: 14 }}>
                                <span className="badge badge--allowed">Permitted</span>
                            </div>
                        </div>
                    </div>
                </div>
            </section>

            {/* Features */}
            <section className="landing__features container">
                <h2 className="section-title" style={{ textAlign: 'center' }}>How It Works</h2>
                <p className="section-subtitle" style={{ textAlign: 'center', margin: '0 auto 48px' }}>
                    A multi-layered deterministic engine backed by curated FSSAI datasets
                </p>
                <div className="landing__features-grid stagger">
                    {FEATURES.map((f, i) => (
                        <div key={i} className="landing__feature-card glass-card animate-fade-in-up">
                            <h3 className="landing__feature-title">{f.title}</h3>
                            <p className="landing__feature-desc">{f.desc}</p>
                        </div>
                    ))}
                </div>
            </section>
        </div>
    )
}
