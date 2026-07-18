// dashboard.js — Dashboard-specific JS enhancements
document.addEventListener('DOMContentLoaded', () => {
    // Animate confidence badges on page load
    document.querySelectorAll('.confidence-bar').forEach(bar => {
        const value = parseFloat(bar.dataset.value || 0);
        setTimeout(() => {
            bar.style.width = `${value * 100}%`;
        }, 300);
    });

    // Upload form loading state
    const uploadForm = document.getElementById('upload-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    if (uploadForm && analyzeBtn) {
        uploadForm.addEventListener('submit', () => {
            analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';
            analyzeBtn.disabled = true;
        });
    }

    // Search form loading state
    const searchBtns = document.querySelectorAll('.btn-secondary[type="submit"]');
    searchBtns.forEach(btn => {
        btn.closest('form')?.addEventListener('submit', () => {
            btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Searching...';
            btn.disabled = true;
        });
    });
});
