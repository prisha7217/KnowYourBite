const API_BASE = 'http://localhost:5001';

export async function analyzeProduct(ingredients, productName = '') {
    const res = await fetch(`${API_BASE}/api/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ingredients, product_name: productName }),
    });
    if (!res.ok) throw new Error('Analysis failed');
    return res.json();
}

export async function ocrExtract(imageFile) {
    const form = new FormData();
    form.append('image', imageFile);
    const res = await fetch(`${API_BASE}/api/ocr`, {
        method: 'POST',
        body: form,
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || 'OCR extraction failed');
    }
    return res.json();
}

export async function ocrAnalyze(imageFile, productName = '') {
    const form = new FormData();
    form.append('image', imageFile);
    if (productName) form.append('product_name', productName);
    const res = await fetch(`${API_BASE}/api/ocr-analyze`, {
        method: 'POST',
        body: form,
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || 'OCR analysis failed');
    }
    return res.json();
}

export async function fetchCategories() {
    const res = await fetch(`${API_BASE}/api/categories`);
    if (!res.ok) throw new Error('Failed to fetch categories');
    return res.json();
}

export async function fetchAdditive(ins) {
    const res = await fetch(`${API_BASE}/api/additive/${ins}`);
    if (!res.ok) throw new Error('Additive not found');
    return res.json();
}

export async function fetchStats() {
    const res = await fetch(`${API_BASE}/api/stats`);
    if (!res.ok) throw new Error('Failed to fetch stats');
    return res.json();
}
