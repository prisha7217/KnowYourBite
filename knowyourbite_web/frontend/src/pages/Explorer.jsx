import { useState, useEffect } from 'react'
import { fetchCategories, fetchAdditive } from '../api'
import './Explorer.css'

export default function Explorer() {
    const [categories, setCategories] = useState([])
    const [catSearch, setCatSearch] = useState('')
    const [insQuery, setInsQuery] = useState('')
    const [additiveResult, setAdditiveResult] = useState(null)
    const [additiveError, setAdditiveError] = useState(null)
    const [additiveLoading, setAdditiveLoading] = useState(false)
    const [catsLoading, setCatsLoading] = useState(true)
    const [expandedRoots, setExpandedRoots] = useState(new Set())

    useEffect(() => {
        fetchCategories()
            .then(setCategories)
            .catch(() => setCategories([]))
            .finally(() => setCatsLoading(false))
    }, [])

    const handleLookup = async () => {
        const q = insQuery.trim()
        if (!q) return
        setAdditiveLoading(true)
        setAdditiveError(null)
        setAdditiveResult(null)
        try {
            const data = await fetchAdditive(q)
            setAdditiveResult(data)
        } catch {
            setAdditiveError(`INS ${q} not found in the database.`)
        } finally {
            setAdditiveLoading(false)
        }
    }

    // Group categories by root code
    const grouped = {}
    categories.forEach((c) => {
        const root = c.code.split('.')[0]
        if (!grouped[root]) grouped[root] = { root, children: [] }
        grouped[root].children.push(c)
    })

    const filteredRoots = Object.values(grouped).filter((g) =>
        g.children.some(
            (c) =>
                c.code.toLowerCase().includes(catSearch.toLowerCase()) ||
                c.name.toLowerCase().includes(catSearch.toLowerCase())
        )
    )

    const toggleRoot = (root) => {
        setExpandedRoots((prev) => {
            const next = new Set(prev)
            if (next.has(root)) next.delete(root)
            else next.add(root)
            return next
        })
    }

    return (
        <div className="explorer container">
            <div className="explorer__header animate-fade-in-up">
                <h1 className="section-title">Database Explorer</h1>
                <p className="section-subtitle">
                    Browse 600+ INS additive codes and 270 FSSAI food categories.
                </p>
            </div>

            <div className="explorer__grid">
                {/* ── INS Lookup ─────────────────────────────────────────────── */}
                <div className="explorer__panel glass-card animate-fade-in-up" style={{ animationDelay: '0.1s' }}>
                    <h2 className="explorer__panel-title">Additive Lookup</h2>
                    <p className="explorer__panel-desc">Enter an INS number to see its details.</p>

                    <div className="explorer__lookup-row">
                        <input
                            className="analyzer__input"
                            placeholder="e.g. 407, 322, 150d"
                            value={insQuery}
                            onChange={(e) => setInsQuery(e.target.value)}
                            onKeyDown={(e) => e.key === 'Enter' && handleLookup()}
                        />
                        <button className="btn btn-primary" onClick={handleLookup} disabled={additiveLoading}>
                            {additiveLoading ? '...' : 'Lookup'}
                        </button>
                    </div>

                    {additiveError && (
                        <div className="analyzer__error" style={{ marginTop: 14 }}>
                            {additiveError}
                        </div>
                    )}

                    {additiveResult && (
                        <div className="explorer__additive-detail animate-fade-in">
                            <h3 className="explorer__additive-name">{additiveResult.name || `INS ${additiveResult.ins}`}</h3>
                            <span className="badge badge--info" style={{ marginBottom: 12 }}>INS {additiveResult.ins}</span>
                            {additiveResult.functional_class && (
                                <div className="explorer__detail-row">
                                    <span className="explorer__detail-label">Function</span>
                                    <span className="explorer__detail-value">{additiveResult.functional_class}</span>
                                </div>
                            )}
                            {additiveResult.functional_class_explanation && (
                                <div className="explorer__detail-row">
                                    <span className="explorer__detail-label">Definition</span>
                                    <span className="explorer__detail-value">{additiveResult.functional_class_explanation}</span>
                                </div>
                            )}
                            {additiveResult.description && (
                                <div className="explorer__detail-row">
                                    <span className="explorer__detail-label">Description</span>
                                    <span className="explorer__detail-value">{additiveResult.description}</span>
                                </div>
                            )}
                        </div>
                    )}
                </div>

                {/* ── Category Browser ───────────────────────────────────────── */}
                <div className="explorer__panel glass-card animate-fade-in-up" style={{ animationDelay: '0.2s' }}>
                    <h2 className="explorer__panel-title">FSSAI Categories</h2>
                    <input
                        className="analyzer__input"
                        placeholder="Search categories..."
                        value={catSearch}
                        onChange={(e) => setCatSearch(e.target.value)}
                        style={{ marginBottom: 16 }}
                    />

                    {catsLoading ? (
                        <p style={{ color: 'var(--text-muted)', textAlign: 'center', padding: 20 }}>Loading categories...</p>
                    ) : filteredRoots.length === 0 ? (
                        <p style={{ color: 'var(--text-muted)', textAlign: 'center', padding: 20 }}>No categories found.</p>
                    ) : (
                        <div className="explorer__cat-list">
                            {filteredRoots.map((g) => {
                                const isOpen = expandedRoots.has(g.root)
                                const rootCat = g.children.find((c) => c.code === g.root) || g.children[0]
                                return (
                                    <div key={g.root} className="explorer__cat-group">
                                        <button className="explorer__cat-root" onClick={() => toggleRoot(g.root)}>
                                            <span className="explorer__cat-arrow">{isOpen ? '▾' : '▸'}</span>
                                            <span className="explorer__cat-code">{g.root}</span>
                                            <span className="explorer__cat-name">{rootCat.name}</span>
                                            <span className="explorer__cat-count">{g.children.length}</span>
                                        </button>
                                        {isOpen && (
                                            <div className="explorer__cat-children">
                                                {g.children
                                                    .filter(
                                                        (c) =>
                                                            c.code.toLowerCase().includes(catSearch.toLowerCase()) ||
                                                            c.name.toLowerCase().includes(catSearch.toLowerCase())
                                                    )
                                                    .map((c) => (
                                                        <div key={c.code} className="explorer__cat-child">
                                                            <span className="explorer__cat-code">{c.code}</span>
                                                            <span className="explorer__cat-child-name">{c.name}</span>
                                                        </div>
                                                    ))}
                                            </div>
                                        )}
                                    </div>
                                )
                            })}
                        </div>
                    )}
                </div>
            </div>
        </div>
    )
}
