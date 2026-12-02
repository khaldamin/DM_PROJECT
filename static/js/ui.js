/**
 * Cupid AI — Shared UI Interactions
 * Handles responsive navigation, keyboard accessibility, scroll states,
 * and dynamic range slider track fills across all pages.
 */

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initScrollHeader();
    initRangeSliders();
});

function initNavigation() {
    const toggle = document.getElementById('navToggle');
    const nav = document.getElementById('primaryNav');
    if (!toggle || !nav) return;

    const setOpen = (isOpen) => {
        nav.classList.toggle('is-open', isOpen);
        toggle.setAttribute('aria-expanded', String(isOpen));
        const icon = toggle.querySelector('i');
        if (icon) {
            icon.className = isOpen ? 'fa-solid fa-xmark' : 'fa-solid fa-bars';
        }
    };

    toggle.addEventListener('click', () => {
        const nextState = !nav.classList.contains('is-open');
        setOpen(nextState);
    });

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && nav.classList.contains('is-open')) {
            setOpen(false);
            toggle.focus();
        }
    });

    document.addEventListener('click', (event) => {
        if (!nav.classList.contains('is-open')) return;
        if (!nav.contains(event.target) && !toggle.contains(event.target)) {
            setOpen(false);
        }
    });

    nav.querySelectorAll('a').forEach((link) => {
        link.addEventListener('click', () => {
            if (window.innerWidth <= 1080) {
                setOpen(false);
            }
        });
    });
}

function initScrollHeader() {
    const header = document.getElementById('siteHeader');
    if (!header) return;

    const updateHeader = () => {
        header.classList.toggle('is-scrolled', window.scrollY > 12);
    };
    updateHeader();
    window.addEventListener('scroll', updateHeader, { passive: true });
}

function updateSliderFill(slider) {
    if (!slider) return;
    const min = parseFloat(slider.min || '0');
    const max = parseFloat(slider.max || '100');
    const val = parseFloat(slider.value || '0');
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    slider.style.setProperty('--slider-pct', `${Math.max(0, Math.min(100, pct))}%`);
}

function initRangeSliders() {
    document.querySelectorAll('input[type="range"]').forEach((slider) => {
        updateSliderFill(slider);
        slider.addEventListener('input', () => updateSliderFill(slider));
    });
}

window.CupidUI = {
    updateSliderFill,
    refreshSliders() {
        document.querySelectorAll('input[type="range"]').forEach(updateSliderFill);
    }
};
