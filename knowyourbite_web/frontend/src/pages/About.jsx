import { useState, useEffect } from 'react'
import { fetchStats } from '../api'
import './About.css'

export default function About() {
    const [stats, setStats] = useState(null)

    useEffect(() => {
        fetchStats().then(setStats).catch(() => { })
    }, [])

    return (
        <div className="about container">
            <div className="about__header animate-fade-in-up">
                <h1 className="section-title">About KnowYourBite</h1>
                <p className="section-subtitle">
                    A food additive regulatory compliance checker built on FSSAI datasets, consensus scoring, and AI-powered explanations.
                </p>
            </div>

            {/* Stats Tiles */}
            {stats && (
                <div className="about__stats stagger">
                    <div className="about__stat glass-card animate-fade-in-up">
                        <span className="about__stat-number">{stats.total_regulations?.toLocaleString()}</span>
                        <span className="about__stat-label">FSSAI Regulations</span>
                    </div>
                    <div className="about__stat glass-card animate-fade-in-up">
                        <span className="about__stat-number">{stats.total_additives?.toLocaleString()}</span>
                        <span className="about__stat-label">INS Additive Codes</span>
                    </div>
                    <div className="about__stat glass-card animate-fade-in-up">
                        <span className="about__stat-number">{stats.total_categories?.toLocaleString()}</span>
                        <span className="about__stat-label">Food Categories</span>
                    </div>
                    <div className="about__stat glass-card animate-fade-in-up">
                        <span className="about__stat-number">{stats.category_roots}</span>
                        <span className="about__stat-label">Category Roots</span>
                    </div>
                </div>
            )}

            {/* Methodology */}
            <div className="about__section glass-card animate-fade-in-up">
                <h2 className="about__section-title">Methodology</h2>
                <div className="about__methodology">
                    <div className="about__method-card">
                        <span className="about__method-num">1</span>
                        <div>
                            <h3 className="about__method-title">Ingredient Parsing &amp; INS Extraction</h3>
                            <p className="about__method-desc">
                                Raw ingredient text is parsed to extract INS (International Numbering System) codes using regex patterns.
                                Handles parenthetical references, "E-number" formats, and multi-part INS codes like 150(d)(iii).
                            </p>
                        </div>
                    </div>
                    <div className="about__method-card">
                        <span className="about__method-num">2</span>
                        <div>
                            <h3 className="about__method-title">Consensus-Based Category Detection</h3>
                            <p className="about__method-desc">
                                Food product category is determined through a multi-source scoring algorithm. Product name keywords are
                                weighted x6, ingredient keywords x2, and INS compatibility voting x1. Semantic token rules from
                                category_rules.json provide additional +50 score boosts.
                            </p>
                        </div>
                    </div>
                    <div className="about__method-card">
                        <span className="about__method-num">3</span>
                        <div>
                            <h3 className="about__method-title">Dominance Hierarchy &amp; Filtering</h3>
                            <p className="about__method-desc">
                                More specific categories dominate broader ones (e.g. 1.1.2 overrides 1.1). The system detects carry-over
                                ingredients vs. product identity categories and prunes implausible matches using root-level dominance.
                            </p>
                        </div>
                    </div>
                    <div className="about__method-card">
                        <span className="about__method-num">4</span>
                        <div>
                            <h3 className="about__method-title">FSSAI Regulation Lookup</h3>
                            <p className="about__method-desc">
                                Each detected INS code is cross-referenced against the FSSAI regulatory database within the matched
                                categories. Parent INS numbers are resolved, max permitted levels are extracted, and associated regulatory
                                notes are retrieved.
                            </p>
                        </div>
                    </div>
                    <div className="about__method-card">
                        <span className="about__method-num">5</span>
                        <div>
                            <h3 className="about__method-title">AI Explanation (Optional)</h3>
                            <p className="about__method-desc">
                                An optional SLM (Microsoft Phi-2) generates 3-line dietary classification summaries grounded in the
                                detected additives. The model runs on CPU and produces Classification, Reason, and Concern outputs.
                            </p>
                        </div>
                    </div>
                </div>
            </div>

            {/* Datasets */}
            {stats && stats.datasets && (
                <div className="about__section glass-card animate-fade-in-up">
                    <h2 className="about__section-title">Datasets</h2>
                    <div className="about__datasets">
                        {stats.datasets.map((d, i) => (
                            <div key={i} className="about__dataset-row">
                                <span className="about__dataset-name">{d.name}</span>
                                <span className="about__dataset-count">{d.rows.toLocaleString()} rows</span>
                            </div>
                        ))}
                    </div>
                </div>
            )}
        </div>
    )
}
