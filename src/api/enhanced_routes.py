"""
Enhanced API Routes & Dashboard Blueprint for Cupid AI.
Provides clean decoupled endpoints for the Model Dashboard, Archetype Explorer,
and structured benchmarking metadata.

To register this Blueprint in Flask without modifying core files:
    from src.api.enhanced_routes import enhanced_bp
    app.register_blueprint(enhanced_bp)
"""

import os
import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template
from src.benchmark_data import load_benchmark_data

enhanced_bp = Blueprint('enhanced', __name__, template_folder='../../templates', static_folder='../../static')
CLUSTERING_NOTICE = "Analyse exploratoire uniquement — non utilisée par le modèle prédictif (silhouette = 0.0851)"


@enhanced_bp.route('/dashboard', methods=['GET'])
def render_dashboard():
    """Serves the interactive Model Performance & Benchmark Dashboard."""
    return render_template('dashboard.html')


@enhanced_bp.route('/archetypes', methods=['GET'])
def render_archetypes():
    """Serves the interactive Personality Archetype Explorer & Quiz."""
    return render_template('archetypes.html', clustering_notice=CLUSTERING_NOTICE)


@enhanced_bp.route('/api/model-comparison', methods=['GET'])
def get_model_comparison():
    """Return the canonical comparison and an explicit provenance status per row."""
    try:
        models, _ = load_benchmark_data()
        return jsonify({"success": True, "models": models})
    except (OSError, ValueError):
        current_app.logger.exception("Canonical model comparison is unavailable.")
        return jsonify({
            "success": False,
            "error": "Les données de comparaison sont temporairement indisponibles.",
        }), 503


@enhanced_bp.route('/api/archetypes', methods=['GET'])
def get_archetypes():
    """Returns profiles and centroids for the 4 personality archetypes."""
    archetypes = [
        {
            "id": 0,
            "name": "The Grounded Stabilizers",
            "population_share": 23.3,
            "description": "Reliable, structured, and empathetic personality with high Agreeableness and Conscientiousness.",
            "centroids": {"openness": 0.50, "extraversion": 0.40, "agreeableness": 0.68, "conscientiousness": 0.45, "chronotype": 0.44, "spontaneity": 0.53, "emotional_expressiveness": 0.32, "career_ambition": 0.48}
        },
        {
            "id": 1,
            "name": "The Dynamic Visionaries",
            "population_share": 25.7,
            "description": "Ambitious, outgoing, and career-driven with high Extraversion and Conscientiousness.",
            "centroids": {"openness": 0.47, "extraversion": 0.65, "agreeableness": 0.60, "conscientiousness": 0.65, "chronotype": 0.60, "spontaneity": 0.40, "emotional_expressiveness": 0.61, "career_ambition": 0.49}
        },
        {
            "id": 2,
            "name": "The Spontaneous Socializers",
            "population_share": 25.9,
            "description": "High spontaneity, present-moment orientation, lively emotional style, and flexible planning.",
            "centroids": {"openness": 0.52, "extraversion": 0.35, "agreeableness": 0.29, "conscientiousness": 0.56, "chronotype": 0.54, "spontaneity": 0.44, "emotional_expressiveness": 0.44, "career_ambition": 0.51}
        },
        {
            "id": 3,
            "name": "The Independent Thinkers",
            "population_share": 25.1,
            "description": "Introspective, analytical, and calm with deep focus and deliberate pacing.",
            "centroids": {"openness": 0.50, "extraversion": 0.61, "agreeableness": 0.45, "conscientiousness": 0.31, "chronotype": 0.42, "spontaneity": 0.63, "emotional_expressiveness": 0.61, "career_ambition": 0.51}
        }
    ]
    return jsonify({"success": True, "archetypes": archetypes})


@enhanced_bp.route('/api/clustering-stats', methods=['GET'])
def get_clustering_stats():
    """Returns intrinsic clustering quality indices."""
    csv_path = os.path.join(
        current_app.root_path, "results", "tables", "clustering_comparison.csv"
    )
    context = {"exploratory_only": True, "message": CLUSTERING_NOTICE}
    try:
        df = pd.read_csv(csv_path)
        if df.empty or not {"Algorithm", "N_Clusters", "Silhouette_Score"}.issubset(df.columns):
            raise ValueError("Clustering comparison has no rows or required columns.")
        # Missing metrics (for example, DBSCAN silhouette) are JSON null values.
        records = df.astype(object).where(pd.notna(df), None).to_dict(orient='records')
        return jsonify({"success": True, **context, "clustering_algorithms": records})
    except FileNotFoundError:
        current_app.logger.warning("Clustering comparison file is unavailable.")
        status = 503
    except Exception:
        current_app.logger.exception("Clustering metrics could not be loaded.")
        status = 500

    return jsonify({
        "success": False,
        **context,
        "error": "Les statistiques de clustering sont temporairement indisponibles.",
    }), status
