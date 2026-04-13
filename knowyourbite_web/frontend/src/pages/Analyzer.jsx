import { useState, useRef, useCallback } from 'react'
import { ocrExtract, analyzeProduct } from '../api'
import './Analyzer.css'

export default function Analyzer() {
    const [mode, setMode] = useState('upload') // 'upload' | 'camera' | 'text'
    const [productName, setProductName] = useState('')
    const [ingredients, setIngredients] = useState('')
    const [imagePreview, setImagePreview] = useState(null)
    const [imageFile, setImageFile] = useState(null)
    const [ocrResult, setOcrResult] = useState(null)
    const [result, setResult] = useState(null)
    const [loading, setLoading] = useState(false)
    const [ocrLoading, setOcrLoading] = useState(false)
    const [error, setError] = useState(null)
    const [cameraStream, setCameraStream] = useState(null)

    const fileInputRef = useRef(null)
    const videoRef = useRef(null)
    const canvasRef = useRef(null)

    // ── Handle file upload ────────────────────────────────────────────
    const handleFileSelect = (e) => {
        const file = e.target.files[0]
        if (!file) return
        setImageFile(file)
        setImagePreview(URL.createObjectURL(file))
        setOcrResult(null)
        setResult(null)
        setError(null)
        setIngredients('')
    }

    // ── Camera ────────────────────────────────────────────────────────
    const startCamera = async () => {
        setMode('camera')
        setError(null)
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } },
            })
            setCameraStream(stream)
            if (videoRef.current) {
                videoRef.current.srcObject = stream
            }
        } catch (err) {
            setError('Camera access denied. Please allow camera permissions or upload an image instead.')
        }
    }

    const stopCamera = useCallback(() => {
        if (cameraStream) {
            cameraStream.getTracks().forEach((t) => t.stop())
            setCameraStream(null)
        }
    }, [cameraStream])

    const capturePhoto = () => {
        if (!videoRef.current || !canvasRef.current) return
        const video = videoRef.current
        const canvas = canvasRef.current
        canvas.width = video.videoWidth
        canvas.height = video.videoHeight
        const ctx = canvas.getContext('2d')
        ctx.drawImage(video, 0, 0)

        canvas.toBlob((blob) => {
            if (!blob) return
            const file = new File([blob], 'capture.jpg', { type: 'image/jpeg' })
            setImageFile(file)
            setImagePreview(canvas.toDataURL('image/jpeg'))
            setOcrResult(null)
            setResult(null)
            setIngredients('')
            stopCamera()
            setMode('upload')
        }, 'image/jpeg', 0.9)
    }

    // ── OCR: extract ingredients from image ───────────────────────────
    const handleOCR = async () => {
        if (!imageFile) {
            setError('Please upload or capture an image first.')
            return
        }
        setOcrLoading(true)
        setError(null)
        setOcrResult(null)
        setResult(null)
        try {
            const data = await ocrExtract(imageFile)
            setOcrResult(data)
            setIngredients(data.ingredients_text || '')
        } catch (e) {
            setError(e.message || 'OCR extraction failed.')
        } finally {
            setOcrLoading(false)
        }
    }

    // ── Analyze extracted ingredients ─────────────────────────────────
    const handleAnalyze = async () => {
        if (!ingredients.trim()) {
            setError('No ingredients found. Extract from an image or type manually.')
            return
        }
        setLoading(true)
        setError(null)
        setResult(null)
        try {
            const data = await analyzeProduct(ingredients, productName)
            setResult(data)
        } catch (e) {
            setError('Analysis failed. Make sure the backend is running on port 5001.')
        } finally {
            setLoading(false)
        }
    }

    const getStatusBadge = (limits) => {
        if (!limits || limits === 'N/A') return { cls: 'badge--not-allowed', text: 'Not Explicitly Listed' }
        return { cls: 'badge--allowed', text: 'Permitted' }
    }

    const resetAll = () => {
        setImageFile(null)
        setImagePreview(null)
        setOcrResult(null)
        setResult(null)
        setIngredients('')
        setProductName('')
        setError(null)
        stopCamera()
        setMode('upload')
        if (fileInputRef.current) fileInputRef.current.value = ''
    }

    return (
        <div className="analyzer container">
            <div className="analyzer__header animate-fade-in-up">
                <h1 className="section-title">Food Additive Analyzer</h1>
                <p className="section-subtitle">
                    Snap or upload a photo of the ingredients label — OCR will extract the text automatically.
                </p>
            </div>

            {/* ── Mode Tabs ────────────────────────────────────────────── */}
            <div className="analyzer__tabs animate-fade-in-up" style={{ animationDelay: '0.05s' }}>
                <button
                    className={`analyzer__tab ${mode === 'upload' ? 'analyzer__tab--active' : ''}`}
                    onClick={() => { stopCamera(); setMode('upload') }}
                >
                    Upload Image
                </button>
                <button
                    className={`analyzer__tab ${mode === 'camera' ? 'analyzer__tab--active' : ''}`}
                    onClick={startCamera}
                >
                    Take Photo
                </button>
                <button
                    className={`analyzer__tab ${mode === 'text' ? 'analyzer__tab--active' : ''}`}
                    onClick={() => { stopCamera(); setMode('text') }}
                >
                    Type Manually
                </button>
            </div>

            {/* ── Camera View ──────────────────────────────────────────── */}
            {mode === 'camera' && (
                <div className="analyzer__camera glass-card animate-fade-in">
                    <video ref={videoRef} autoPlay playsInline muted className="analyzer__video" />
                    <canvas ref={canvasRef} style={{ display: 'none' }} />
                    <div className="analyzer__camera-controls">
                        <button className="btn btn-primary analyzer__capture-btn" onClick={capturePhoto}>
                            Capture
                        </button>
                        <button className="btn btn-secondary" onClick={() => { stopCamera(); setMode('upload') }}>
                            Cancel
                        </button>
                    </div>
                </div>
            )}

            {/* ── Upload / Preview ─────────────────────────────────────── */}
            {mode === 'upload' && (
                <div className="analyzer__upload glass-card animate-fade-in-up" style={{ animationDelay: '0.1s' }}>
                    {!imagePreview ? (
                        <div
                            className="analyzer__dropzone"
                            onClick={() => fileInputRef.current?.click()}
                            onDragOver={(e) => e.preventDefault()}
                            onDrop={(e) => {
                                e.preventDefault()
                                const file = e.dataTransfer.files[0]
                                if (file) {
                                    setImageFile(file)
                                    setImagePreview(URL.createObjectURL(file))
                                    setOcrResult(null)
                                    setResult(null)
                                    setIngredients('')
                                }
                            }}
                        >
                            <span className="analyzer__dropzone-icon">+</span>
                            <p className="analyzer__dropzone-text">
                                <strong>Click to upload</strong> or drag & drop an ingredients label photo
                            </p>
                            <p className="analyzer__dropzone-hint">JPG, PNG, WEBP supported</p>
                        </div>
                    ) : (
                        <div className="analyzer__preview">
                            <img src={imagePreview} alt="Uploaded label" className="analyzer__preview-img" />
                            <div className="analyzer__preview-actions">
                                <button className="btn btn-primary" onClick={handleOCR} disabled={ocrLoading}>
                                    {ocrLoading ? 'Extracting text...' : 'Extract Ingredients'}
                                </button>
                                <button className="btn btn-secondary" onClick={resetAll}>
                                    Clear
                                </button>
                            </div>
                        </div>
                    )}
                    <input
                        ref={fileInputRef}
                        type="file"
                        accept="image/*"
                        capture="environment"
                        style={{ display: 'none' }}
                        onChange={handleFileSelect}
                    />
                </div>
            )}

            {/* ── OCR Results ──────────────────────────────────────────── */}
            {ocrResult && (
                <div className="analyzer__ocr-result glass-card animate-fade-in-up">
                    <h2 className="analyzer__section-title">Extracted Ingredients</h2>
                    {ocrResult.refined_ingredients && ocrResult.refined_ingredients.length > 0 && (
                        <div className="analyzer__refined-tags">
                            {ocrResult.refined_ingredients.map((ing, i) => (
                                <span key={i} className="analyzer__ingredient-tag">{ing}</span>
                            ))}
                        </div>
                    )}
                    <div className="analyzer__field" style={{ marginTop: 16 }}>
                        <label className="analyzer__label">Edit extracted text if needed</label>
                        <textarea
                            className="analyzer__textarea"
                            rows={4}
                            value={ingredients}
                            onChange={(e) => setIngredients(e.target.value)}
                        />
                    </div>
                    <div className="analyzer__field">
                        <label className="analyzer__label">Product Name (optional)</label>
                        <input
                            className="analyzer__input"
                            placeholder="e.g. Strawberry Milk Shake"
                            value={productName}
                            onChange={(e) => setProductName(e.target.value)}
                        />
                    </div>
                    <button
                        className="btn btn-primary analyzer__submit"
                        onClick={handleAnalyze}
                        disabled={loading}
                    >
                        {loading ? 'Analyzing...' : 'Analyze Regulations'}
                    </button>
                </div>
            )}

            {/* ── Manual Text Input ────────────────────────────────────── */}
            {mode === 'text' && (
                <div className="analyzer__form glass-card animate-fade-in-up" style={{ animationDelay: '0.1s' }}>
                    <div className="analyzer__field">
                        <label className="analyzer__label">Product Name (optional)</label>
                        <input
                            className="analyzer__input"
                            placeholder="e.g. Strawberry Milk Shake"
                            value={productName}
                            onChange={(e) => setProductName(e.target.value)}
                        />
                    </div>
                    <div className="analyzer__field">
                        <label className="analyzer__label">Ingredients List</label>
                        <textarea
                            className="analyzer__textarea"
                            rows={5}
                            placeholder="e.g. Milk, Sugar, Emulsifier (INS 471), Stabilizer (INS 407)..."
                            value={ingredients}
                            onChange={(e) => setIngredients(e.target.value)}
                        />
                    </div>
                    <button
                        className="btn btn-primary analyzer__submit"
                        onClick={handleAnalyze}
                        disabled={loading}
                    >
                        {loading ? 'Analyzing...' : 'Analyze Regulations'}
                    </button>
                </div>
            )}

            {/* ── Error ────────────────────────────────────────────────── */}
            {error && (
                <div className="analyzer__error animate-fade-in">
                    {error}
                </div>
            )}

            {/* ── Results ──────────────────────────────────────────────── */}
            {result && (
                <div className="analyzer__results animate-fade-in-up">
                    {/* Context */}
                    {result.meta && (
                        <div className="analyzer__section glass-card">
                            <h2 className="analyzer__section-title">Analysis Context</h2>
                            <div className="analyzer__meta-grid">
                                {result.meta.product_name && (
                                    <div className="analyzer__meta-item">
                                        <span className="analyzer__meta-label">Product</span>
                                        <span className="analyzer__meta-value">{result.meta.product_name}</span>
                                    </div>
                                )}
                                <div className="analyzer__meta-item">
                                    <span className="analyzer__meta-label">Dietary</span>
                                    <span className="analyzer__meta-value">
                                        <span className={`badge ${result.meta.dietary_preference === 'Vegetarian' ? 'badge--allowed' : 'badge--conditional'}`}>
                                            {result.meta.dietary_preference}
                                        </span>
                                    </span>
                                </div>
                                <div className="analyzer__meta-item">
                                    <span className="analyzer__meta-label">Detected Additives</span>
                                    <div className="analyzer__meta-tags">
                                        {(result.meta.detected_additives || []).map((a, i) => (
                                            <span key={i} className="badge badge--info">INS {a}</span>
                                        ))}
                                        {(result.meta.detected_additives || []).length === 0 && (
                                            <span className="analyzer__meta-none">No additives detected</span>
                                        )}
                                    </div>
                                </div>
                                <div className="analyzer__meta-item">
                                    <span className="analyzer__meta-label">Matched Categories</span>
                                    <div className="analyzer__meta-tags">
                                        {(result.meta.context_categories || []).map((c, i) => (
                                            <span key={i} className="badge badge--info">{c}</span>
                                        ))}
                                    </div>
                                </div>
                            </div>
                        </div>
                    )}

                    {/* ML Health Risk Score */}
                    {result.health_risk && (
                        <div className="analyzer__section glass-card" style={{ borderLeft: '4px solid #28a745' }}>
                            <h2 className="analyzer__section-title">ML Health Risk Score</h2>
                            <div className="analyzer__meta-item" style={{ marginBottom: 0 }}>
                                <span className={`badge`} style={{ 
                                    backgroundColor: result.health_risk.tier_id === 0 ? '#d4edda' : result.health_risk.tier_id === 1 ? '#fff3cd' : '#f8d7da',
                                    color: result.health_risk.tier_id === 0 ? '#155724' : result.health_risk.tier_id === 1 ? '#856404' : '#721c24',
                                    padding: '8px 12px', fontSize: '14px'
                                }}>
                                    Risk Tier: {result.health_risk.tier_label} (Score: {result.health_risk.estimated_score}/100)
                                </span>
                                {result.health_risk.is_ml_prediction && (
                                    <small style={{ color: 'green', display: 'block', marginTop: '8px' }}>✓ Random Forest Prediction</small>
                                )}
                            </div>
                        </div>
                    )}

                    {/* RAG Context */}
                    {result.rag_context && (
                        <div className="analyzer__section glass-card" style={{ borderLeft: '4px solid #f6a821' }}>
                            <h2 className="analyzer__section-title">Regulatory Context (RAG)</h2>
                            <div style={{
                                fontFamily: 'monospace', fontSize: '12px', background: '#eee', 
                                padding: '10px', borderRadius: '4px', whiteSpace: 'pre-wrap', 
                                maxHeight: '200px', overflowY: 'auto', color: '#333'
                            }}>
                                {result.rag_context}
                            </div>
                        </div>
                    )}

                    {/* Regulatory */}
                    {result.regulatory_analysis && Object.keys(result.regulatory_analysis).length > 0 && (
                        <div className="analyzer__section glass-card">
                            <h2 className="analyzer__section-title">Regulatory Limits</h2>
                            <div className="analyzer__additives stagger">
                                {Object.entries(result.regulatory_analysis).map(([ins, data]) => {
                                    const badge = getStatusBadge(data.plausible_max_levels)
                                    return (
                                        <div key={ins} className="analyzer__additive-card animate-fade-in-up">
                                            <div className="analyzer__additive-header">
                                                <span className="analyzer__additive-ins">INS {ins}</span>
                                                <span className={`badge ${badge.cls}`}>{badge.text}</span>
                                            </div>
                                            <div className="analyzer__additive-body">
                                                <div className="analyzer__additive-row">
                                                    <span className="analyzer__additive-label">Plausible Limits</span>
                                                    <span className="analyzer__additive-value">{data.plausible_max_levels}</span>
                                                </div>
                                                {data.notes && data.notes.length > 0 && (
                                                    <div className="analyzer__additive-row">
                                                        <span className="analyzer__additive-label">Notes</span>
                                                        <span className="analyzer__additive-value">{data.notes.join('; ')}</span>
                                                    </div>
                                                )}
                                                <div className="analyzer__additive-row">
                                                    <span className="analyzer__additive-label">Explanation</span>
                                                    <span className="analyzer__additive-value analyzer__additive-value--muted">{data.explanation}</span>
                                                </div>
                                            </div>
                                        </div>
                                    )
                                })}
                            </div>
                        </div>
                    )}

                    {/* SLM Explanation */}
                    {result.slm_explanation && (
                        <div className="analyzer__section glass-card" style={{ borderLeft: '4px solid #6f42c1' }}>
                            <h2 className="analyzer__section-title">AI Dietary & Regulatory Explanation (Phi-3)</h2>
                            <p className="analyzer__slm-text" style={{ whiteSpace: 'pre-wrap', lineHeight: '1.6' }}>
                                {result.slm_explanation}
                            </p>
                            <small style={{ color: '#666', marginTop: '10px', display: 'block' }}>Powered by locally-hosted Ollama</small>
                        </div>
                    )}
                </div>
            )}
        </div>
    )
}
