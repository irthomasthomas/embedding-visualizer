#!/usr/bin/env python3
"""
Embedding Visualizer - A CLI tool for visualizing text embeddings in 2D/3D space.
"""

import argparse
import sys
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Optional

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

def load_texts(input_source: str) -> List[str]:
    """Load texts from file or command line arguments."""
    if Path(input_source).exists():
        with open(input_source, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f if line.strip()]
    else:
        return input_source.split('\n') if '\n' in input_source else [input_source]

def reduce_dimensions(embeddings: np.ndarray, method: str = 'pca', n_components: int = 2) -> np.ndarray:
    """Reduce dimensionality of embeddings."""
    if method == 'pca':
        reducer = PCA(n_components=n_components)
    elif method == 'tsne':
        perplexity = min(30, len(embeddings) - 1) if len(embeddings) > 1 else 1
        reducer = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    elif method == 'umap':
        if not HAS_UMAP:
            raise ImportError("UMAP not installed. Install with: pip install umap-learn")
        reducer = umap.UMAP(n_components=n_components, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return reducer.fit_transform(embeddings)

def create_visualization(coords: np.ndarray, texts: List[str], method: str, output_path: str, 
                         n_components: int = 2) -> None:
    """Create interactive visualization with Plotly."""
    
    # Truncate long text for hover
    truncated_texts = [t[:100] + '...' if len(t) > 100 else t for t in texts]
    
    if n_components == 2:
        fig = px.scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            hover_name=truncated_texts,
            title=f'Text Embeddings - {method.upper()}',
            labels={'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2'}
        )
    else:  # 3D
        fig = px.scatter_3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            hover_name=truncated_texts,
            title=f'Text Embeddings - {method.upper()} (3D)',
            labels={'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2', 'z': f'{method.upper()} 3'}
        )
    
    # Add text labels
    fig.update_traces(textposition='top center', textfont_size=10)
    
    # Save as standalone HTML
    fig.write_html(output_path, include_plotlyjs=True)
    print(f"Visualization saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Visualize text embeddings in 2D/3D space.')
    parser.add_argument('input', nargs='*', help='Text strings or file containing texts (one per line)')
    parser.add_argument('--output', '-o', default='embeddings_viz.html', help='Output HTML file')
    parser.add_argument('--model', '-m', default='all-MiniLM-L6-v2', 
                       help='Sentence transformer model (default: all-MiniLM-L6-v2)')
    parser.add_argument('--method', '-M', default='pca', choices=['pca', 'tsne', 'umap'],
                       help='Dimensionality reduction method')
    parser.add_argument('--dim', '-d', type=int, default=2, choices=[2, 3],
                       help='Output dimensions (2 or 3)')
    parser.add_argument('--file', '-f', help='File containing texts (one per line)')
    
    args = parser.parse_args()
    
    # Collect all texts
    texts = []
    if args.file:
        texts.extend(load_texts(args.file))
    if args.input:
        for inp in args.input:
            texts.extend(load_texts(inp))
    
    if not texts:
        print("Error: No input texts provided. Use arguments or --file.")
        sys.exit(1)
    
    if len(texts) < 2:
        print("Error: Need at least 2 texts for visualization.")
        sys.exit(1)
    
    print(f"Loading model: {args.model}")
    model = SentenceTransformer(args.model)
    
    print(f"Generating embeddings for {len(texts)} texts...")
    embeddings = model.encode(texts, show_progress_bar=True)
    
    print(f"Reducing dimensions with {args.method}...")
    coords = reduce_dimensions(embeddings, method=args.method, n_components=args.dim)
    
    print("Creating visualization...")
    create_visualization(coords, texts, args.method, args.output, args.dim)
    
    print("Done!")

if __name__ == '__main__':
    main()
