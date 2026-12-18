"""
ChEMBL Curation Dashboard
Interactive exploration of curated bioactivity data.
Run: streamlit run dashboard/app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
from io import StringIO

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from chembl_curator.export import export_curated, EXPORT_SCHEMAS
from rdkit import Chem
from rdkit.Chem import AllChem
import base64
import io

# Handle RDKit Draw import failure on Windows
try:
    from rdkit.Chem import Draw
    HAS_DRAW = True
except ImportError:
    HAS_DRAW = False
    Draw = None

# For radar chart
import math

# Page config
st.set_page_config(
    page_title="ChEMBL Curation Explorer",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; color: #1f77b4; margin-bottom: 0.5rem;}
    .metric-card {background: #f0f2f6; padding: 1rem; border-radius: 0.5rem; margin: 0.5rem 0;}
    .structure-img {max-width: 200px; max-height: 200px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading curated data...")
def load_data(parquet_path: str) -> pd.DataFrame:
    """Load curated parquet with caching."""
    df = pd.read_parquet(parquet_path)
    return df


def smiles_to_png_base64(smiles: str, size: tuple = (200, 200)) -> str:
    """Convert SMILES to base64 PNG for display."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        mol = Chem.Mol(mol)  # Copy
        AllChem.Compute2DCoords(mol)
        img = Draw.MolToImage(mol, size=size)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def render_structure_column(df: pd.DataFrame, smiles_col: str = 'clean_smiles') -> pd.DataFrame:
    """Add structure image column for display."""
    df = df.copy()
    df['Structure'] = df[smiles_col].apply(
        lambda x: f"data:image/png;base64,{smiles_to_png_base64(x)}" if pd.notna(x) else ""
    )
    return df


def create_developability_radar(row: pd.Series) -> go.Figure:
    """Create radar chart for compound developability profile."""
    dev_metrics = {
        'PAINS\nClean': 1 - int(row.get('pains_alert', 0)),
        'Ro5\nCompliant': int(row.get('ro5_pass', 0)),
        'Good\nSolubility': 1 - int(row.get('solubility_risk', 0)),
        'Good\nPermeability': 1 - int(row.get('permeability_risk', 0)),
        'BBB\nPermeable': 1 - int(row.get('bbb_risk', 0)),
        'Defined\nChirality': 1 - int(row.get('chirality_risk', 0)),
    }
    
    categories = list(dev_metrics.keys())
    values = list(dev_metrics.values())
    values += values[:1]  # Close the polygon
    categories += categories[:1]
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        fillcolor='rgba(31, 119, 180, 0.3)',
        line=dict(color='#1f77b4', width=2),
        name='Developability'
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        height=300,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig


def create_potency_vs_dev_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter: pX vs developability score."""
    dev_cols = ['pains_alert', 'ro5_pass', 'solubility_risk', 'permeability_risk', 'bbb_risk', 'chirality_risk']
    available = [c for c in dev_cols if c in df.columns]
    if not available:
        return go.Figure()
    
    df = df.copy()
    # Developability score: 0-6 (higher = better)
    df['dev_score'] = 0
    for col in available:
        if col in ['pains_alert', 'solubility_risk', 'permeability_risk', 'bbb_risk', 'chirality_risk']:
            df['dev_score'] += (~df[col].astype(bool)).astype(int)
        elif col == 'ro5_pass':
            df['dev_score'] += df[col].astype(int)
    
    fig = px.scatter(
        df.dropna(subset=['pX']),
        x='pX', y='dev_score',
        color='assay_format' if 'assay_format' in df.columns else None,
        hover_data=['molecule_chembl_id', 'clean_smiles', 'standard_type'],
        title="Potency vs Developability Score (0-6, higher=better)",
        labels={'pX': 'pX (Potency)', 'dev_score': 'Developability Score'},
        height=400
    )
    fig.update_traces(marker=dict(size=8, opacity=0.7, line=dict(width=0.5, color='white')))
    return fig


def create_standard_type_violin(df: pd.DataFrame) -> go.Figure:
    """Violin plot of potency by standard_type."""
    if 'standard_type' not in df.columns:
        return go.Figure()
    
    # Keep major types only
    major_types = ['IC50', 'EC50', 'Ki', 'Kd', 'AC50', 'IC90', 'EC90', 'GI50']
    plot_df = df[df['standard_type'].isin(major_types)].copy()
    
    if len(plot_df) == 0:
        return go.Figure()
    
    fig = px.violin(
        plot_df, x='standard_type', y='pX',
        color='standard_type',
        box=True, points='outliers',
        title="Potency Distribution by Activity Type",
        labels={'standard_type': 'Activity Type', 'pX': 'pX'},
        height=400
    )
    fig.update_layout(showlegend=False)
    return fig


def create_assay_format_cellline_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap: assay format vs cell line counts."""
    if 'assay_format' not in df.columns or 'cell_line' not in df.columns:
        return go.Figure()
    
    # Top cell lines
    top_cells = df['cell_line'].value_counts().head(10).index
    plot_df = df[df['cell_line'].isin(top_cells)].copy()
    
    pivot = pd.crosstab(plot_df['cell_line'], plot_df['assay_format'])
    
    fig = px.imshow(
        pivot.values,
        x=pivot.columns,
        y=pivot.index,
        color_continuous_scale='Blues',
        title="Assay Format vs Cell Line (Top 10)",
        labels=dict(x="Assay Format", y="Cell Line", color="Count"),
        height=400
    )
    return fig


def filter_dataframe(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply filters to dataframe."""
    result = df.copy()
    
    if filters.get('pX_min') is not None:
        result = result[result['pX'] >= filters['pX_min']]
    if filters.get('pX_max') is not None:
        result = result[result['pX'] <= filters['pX_max']]
    if filters.get('assay_formats'):
        result = result[result['assay_format'].isin(filters['assay_formats'])]
    if filters.get('cell_lines'):
        result = result[result['cell_line'].isin(filters['cell_lines'])]
    if filters.get('targets'):
        result = result[result['target_pref_name'].isin(filters['targets'])]
    if filters.get('pains_only') == False:
        result = result[~result['pains_alert']]
    if filters.get('ro5_only'):
        result = result[result['ro5_pass']]
    
    return result


def main():
    # Header
    st.markdown('<h1 class="main-header">🧪 ChEMBL Curation Explorer</h1>', unsafe_allow_html=True)
    st.markdown("Explore curated bioactivity data with ontology annotations, developability flags, and structure visualization.")
    
    # Sidebar: Data source
    st.sidebar.header("📁 Data Source")
    
    # Get project root (parent of dashboard/)
    project_root = Path(__file__).parent.parent
    
    # Default to latest curated file
    curated_dir = project_root / "data" / "curated"
    parquet_files = list(curated_dir.glob("*.parquet")) if curated_dir.exists() else []
    
    # Fallback: check for sample data
    sample_dir = project_root / "sample_data"
    sample_files = list(sample_dir.glob("*.parquet")) if sample_dir.exists() else []
    
    # Debug: show what's found
    st.sidebar.caption(f"Found: {len(parquet_files)} curated, {len(sample_files)} sample")
    
    if not parquet_files and not sample_files:
        st.error("No curated parquet files found in `data/curated/` or `sample_data/`.")
        st.code("python -m scripts.curate_cli --target EGFR --output data/curated/EGFR_curated.parquet")
        return
    
    # Combine both sources
    all_files = parquet_files + sample_files
    selected_file = st.sidebar.selectbox(
        "Select curated dataset",
        options=all_files,
        format_func=lambda x: x.name
    )
    
    # Load data
    df = load_data(str(selected_file))
    
    # Sidebar: Filters
    st.sidebar.header("🔍 Filters")
    
    # Potency range
    pX_min, pX_max = float(df['pX'].min()), float(df['pX'].max())
    potency_range = st.sidebar.slider(
        "pX (potency) range",
        min_value=pX_min, max_value=pX_max,
        value=(pX_min, pX_max),
        step=0.1,
        help="pX = -log10(value_nM / 1e9). Higher = more potent."
    )
    
    # Assay format
    assay_formats = sorted(df['assay_format'].dropna().unique())
    selected_formats = st.sidebar.multiselect(
        "Assay format",
        options=assay_formats,
        default=assay_formats
    )
    
    # Cell lines
    cell_lines = sorted(df['cell_line'].dropna().unique())
    selected_cell_lines = st.sidebar.multiselect(
        "Cell line",
        options=cell_lines,
        default=cell_lines
    )
    
    # Targets
    targets = sorted(df['target_pref_name'].dropna().unique()) if 'target_pref_name' in df.columns else []
    selected_targets = st.sidebar.multiselect(
        "Target",
        options=targets,
        default=targets
    )
    
    # Quality filters
    st.sidebar.subheader("Quality Filters")
    exclude_pains = st.sidebar.checkbox("Exclude PAINS alerts", value=False)
    ro5_only = st.sidebar.checkbox("Ro5 compliant only", value=False)
    
    filters = {
        'pX_min': potency_range[0],
        'pX_max': potency_range[1],
        'assay_formats': selected_formats,
        'cell_lines': selected_cell_lines,
        'targets': selected_targets,
        'pains_only': not exclude_pains,
        'ro5_only': ro5_only
    }
    
    # Apply filters
    filtered_df = filter_dataframe(df, filters)
    
    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Records", len(filtered_df), delta=f"{len(filtered_df) - len(df)} vs total")
    with col2:
        st.metric("Unique Compounds", filtered_df['molecule_chembl_id'].nunique())
    with col3:
        st.metric("Unique Assays", filtered_df['assay_chembl_id'].nunique())
    with col4:
        st.metric("PAINS Alerts", int(filtered_df['pains_alert'].sum()))
    with col5:
        st.metric("Ro5 Pass", f"{(filtered_df['ro5_pass'].mean()*100):.1f}%")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "📈 SAR Explorer", "🔬 Assay Analytics", "🧪 Developability", "📋 Compound Table"])
    
    # Tab 1: Overview
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Potency Distribution")
            fig = px.histogram(
                filtered_df, x='pX', nbins=30,
                title="pX Distribution",
                labels={'pX': 'pX (-log M)', 'count': 'Count'},
                color_discrete_sequence=['#1f77b4']
            )
            fig.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True, key="overview_potency_hist")
        
        with col2:
            st.subheader("Assay Format Breakdown")
            format_counts = filtered_df['assay_format'].value_counts().reset_index()
            format_counts.columns = ['Format', 'Count']
            fig = px.pie(
                format_counts, values='Count', names='Format',
                title="Assay Formats",
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True, key="overview_format_pie")
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Cell Line Distribution")
            if 'cell_line' in filtered_df.columns:
                cell_counts = filtered_df['cell_line'].value_counts().head(10).reset_index()
                cell_counts.columns = ['Cell Line', 'Count']
                fig = px.bar(
                    cell_counts, x='Cell Line', y='Count',
                    title="Top 10 Cell Lines",
                    color='Count', color_continuous_scale='Blues'
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True, key="overview_cellline_bar")
        
        with col4:
            st.subheader("Developability Summary")
            dev_cols = ['pains_alert', 'ro5_pass', 'solubility_risk', 'permeability_risk', 'bbb_risk', 'chirality_risk']
            available = [c for c in dev_cols if c in filtered_df.columns]
            if available:
                dev_data = []
                for col in available:
                    if filtered_df[col].dtype == bool:
                        dev_data.append({
                            'Metric': col.replace('_', ' ').title(),
                            'Pass %': f"{(~filtered_df[col]).mean()*100:.1f}%" if 'alert' in col or 'risk' in col else f"{filtered_df[col].mean()*100:.1f}%",
                            'Count': int((~filtered_df[col]).sum()) if 'alert' in col or 'risk' in col else int(filtered_df[col].sum())
                        })
                dev_df = pd.DataFrame(dev_data)
                st.dataframe(dev_df, use_container_width=True, hide_index=True)
        
        # Standard type comparison
        st.subheader("Potency by Activity Type")
        fig = create_standard_type_violin(filtered_df)
        st.plotly_chart(fig, use_container_width=True, key="overview_violin")
    
    # Tab 2: SAR Explorer
    with tab2:
        st.subheader("Structure-Activity Relationship")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            x_axis = st.selectbox("X-axis", options=['mol_weight', 'num_heavy_atoms', 'num_rotatable_bonds', 'tpsa', 'logp'], 
                                  index=0, format_func=lambda x: x.replace('_', ' ').title())
            y_axis = st.selectbox("Y-axis", options=['pX', 'value_nM'], index=0)
            color_by = st.selectbox("Color by", options=['assay_format', 'cell_line', 'pains_alert', 'ro5_pass'], index=0)
            size_by = st.selectbox("Size by", options=['None', 'mol_weight', 'num_heavy_atoms'], index=0)
        
        with col2:
            plot_df = filtered_df.dropna(subset=[x_axis, y_axis]).copy()
            if len(plot_df) > 0:
                size_arg = size_by if size_by != 'None' else None
                fig = px.scatter(
                    plot_df, x=x_axis, y=y_axis,
                    color=color_by, size=size_arg,
                    hover_data=['molecule_chembl_id', 'clean_smiles', 'standard_type', 'assay_chembl_id'],
                    title=f"{y_axis} vs {x_axis.replace('_', ' ').title()}",
                    labels={x_axis: x_axis.replace('_', ' ').title(), y_axis: y_axis},
                    height=500
                )
                fig.update_traces(marker=dict(opacity=0.7, line=dict(width=0.5, color='white')))
                st.plotly_chart(fig, use_container_width=True, key="sar_scatter")
            else:
                st.warning("No data for selected axes.")
        
        # Potency vs Developability
        st.subheader("Potency vs Developability")
        fig = create_potency_vs_dev_scatter(filtered_df)
        st.plotly_chart(fig, use_container_width=True, key="sar_potency_dev")
        
        # SAR table for selected points
        st.subheader("Top Compounds by Potency")
        top_n = st.slider("Show top N", 5, 50, 10)
        top_compounds = filtered_df.nlargest(top_n, 'pX')[
            ['molecule_chembl_id', 'clean_smiles', 'pX', 'standard_type', 'assay_format', 'cell_line', 'pains_alert', 'ro5_pass']
        ]
        st.dataframe(top_compounds, use_container_width=True, hide_index=True)
    
    # Tab 3: Assay Analytics
    with tab3:
        st.subheader("Assay Analytics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Potency by Assay Format**")
            fig = px.box(
                filtered_df, x='assay_format', y='pX',
                color='assay_format',
                title="pX Distribution by Assay Format",
                labels={'assay_format': 'Assay Format', 'pX': 'pX'}
            )
            fig.update_layout(showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True, key="assay_box")
        
        with col2:
            st.markdown("**BAO Format Coverage**")
            if 'bao_format_label' in filtered_df.columns:
                bao_counts = filtered_df['bao_format_label'].value_counts().reset_index()
                bao_counts.columns = ['BAO Format', 'Count']
                fig = px.bar(
                    bao_counts, x='BAO Format', y='Count',
                    title="Records per BAO Format",
                    color='Count', color_continuous_scale='Viridis'
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True, key="assay_bao_bar")
        
        # Assay Format vs Cell Line Heatmap
        st.subheader("Assay Format vs Cell Line")
        fig = create_assay_format_cellline_heatmap(filtered_df)
        st.plotly_chart(fig, use_container_width=True, key="assay_heatmap")
        
        # Readout methods
        if 'readout_methods_str' in filtered_df.columns:
            st.markdown("**Readout Methods**")
            all_methods = []
            for methods in filtered_df['readout_methods_str'].dropna():
                all_methods.extend([m.strip() for m in methods.split(';') if m.strip()])
            if all_methods:
                method_counts = pd.Series(all_methods).value_counts().reset_index()
                method_counts.columns = ['Method', 'Count']
                fig = px.bar(
                    method_counts, x='Method', y='Count',
                    title="Readout Method Frequency",
                    color='Count', color_continuous_scale='Plasma'
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True, key="assay_readout_bar")
        
        # Cellosaurus mapping
        if 'cellosaurus_id' in filtered_df.columns:
            mapped = filtered_df['cellosaurus_id'].notna().sum()
            total = len(filtered_df)
            st.info(f"Cellosaurus mapping: {mapped}/{total} records ({mapped/total*100:.1f}%)")
    
    # Tab 4: Developability
    with tab4:
        st.subheader("Developability Analysis")
        
        # Compound selector for radar
        if len(filtered_df) > 0:
            compound_options = filtered_df[['molecule_chembl_id', 'clean_smiles', 'pX']].copy()
            compound_options['label'] = compound_options['molecule_chembl_id'] + " (pX=" + compound_options['pX'].round(2).astype(str) + ")"
            
            selected_idx = st.selectbox(
                "Select compound for developability radar",
                range(len(compound_options)),
                format_func=lambda i: compound_options.iloc[i]['label']
            )
            
            selected_row = filtered_df.iloc[selected_idx]
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown("**Developability Radar**")
                radar_fig = create_developability_radar(selected_row)
                st.plotly_chart(radar_fig, use_container_width=True, key="dev_radar")
                
                # Show raw flags
                st.markdown("**Flags**")
                flags_data = {
                    'PAINS Alert': '⚠️ Yes' if selected_row.get('pains_alert', False) else '✅ No',
                    'Ro5 Compliant': '✅ Yes' if selected_row.get('ro5_pass', False) else '⚠️ No',
                    'Solubility Risk': '⚠️ Yes' if selected_row.get('solubility_risk', False) else '✅ No',
                    'Permeability Risk': '⚠️ Yes' if selected_row.get('permeability_risk', False) else '✅ No',
                    'BBB Risk': '⚠️ Yes' if selected_row.get('bbb_risk', False) else '✅ No',
                    'Chirality Risk': '⚠️ Yes' if selected_row.get('chirality_risk', False) else '✅ No',
                }
                for k, v in flags_data.items():
                    st.write(f"{k}: {v}")
            
            with col2:
                # Structure
                if 'clean_smiles' in selected_row and pd.notna(selected_row['clean_smiles']):
                    st.markdown("**Structure**")
                    structure_img = smiles_to_png_base64(selected_row['clean_smiles'], (300, 300))
                    if structure_img:
                        st.image(f"data:image/png;base64,{structure_img}")
                
                # Properties
                st.markdown("**Properties**")
                prop_cols = ['mol_weight', 'logp', 'tpsa', 'num_heavy_atoms', 'num_rotatable_bonds', 'num_hbd', 'num_hba']
                available_props = [c for c in prop_cols if c in selected_row.index]
                for c in available_props:
                    val = selected_row[c]
                    if pd.notna(val):
                        st.write(f"{c.replace('_', ' ').title()}: {val:.2f}" if isinstance(val, float) else f"{c.replace('_', ' ').title()}: {val}")
        
        # Developability distribution across dataset
        st.markdown("---")
        st.subheader("Dataset Developability Distribution")
        
        col1, col2 = st.columns(2)
        with col1:
            fig = create_potency_vs_dev_scatter(filtered_df)
            st.plotly_chart(fig, use_container_width=True, key="dev_scatter")
        with col2:
            # Flag counts
            dev_cols = ['pains_alert', 'ro5_pass', 'solubility_risk', 'permeability_risk', 'bbb_risk', 'chirality_risk']
            available = [c for c in dev_cols if c in filtered_df.columns]
            if available:
                flag_data = []
                for col in available:
                    if filtered_df[col].dtype == bool:
                        flag_data.append({
                            'Flag': col.replace('_', ' ').title(),
                            'Alert %': f"{(filtered_df[col]).mean()*100:.1f}%" if 'alert' in col or 'risk' in col else f"{(~filtered_df[col]).mean()*100:.1f}%",
                            'Count': int(filtered_df[col].sum()) if 'alert' in col or 'risk' in col else int((~filtered_df[col]).sum())
                        })
                flag_df = pd.DataFrame(flag_data)
                st.dataframe(flag_df, use_container_width=True, hide_index=True)
    
    # Tab 5: Compound Table
    with tab5:
        st.subheader("Compound Browser")
        
        # Column selection
        all_cols = filtered_df.columns.tolist()
        default_cols = ['molecule_chembl_id', 'clean_smiles', 'pX', 'standard_type', 'standard_relation', 
                        'assay_format', 'cell_line', 'bao_format_label', 'readout_methods_str',
                        'pains_alert', 'ro5_pass', 'mol_weight', 'logp']
        available_defaults = [c for c in default_cols if c in all_cols]
        
        selected_cols = st.multiselect(
            "Columns to display",
            options=all_cols,
            default=available_defaults[:10]
        )
        
        # Pagination
        page_size = st.selectbox("Rows per page", [25, 50, 100, 200], index=1)
        total_pages = max(1, (len(filtered_df) + page_size - 1) // page_size)
        page = st.number_input("Page", 1, total_pages, 1) - 1
        
        start_idx = page * page_size
        end_idx = min(start_idx + page_size, len(filtered_df))
        display_df = filtered_df.iloc[start_idx:end_idx]
        
        if selected_cols:
            display_df = display_df[selected_cols]
        
        # Add structure column if smiles present
        if 'clean_smiles' in display_df.columns:
            display_df = render_structure_column(display_df)
            # Reorder to show structure first
            cols = ['Structure'] + [c for c in display_df.columns if c != 'Structure']
            display_df = display_df[cols]
        
        # Display with structure rendering
        st.markdown(f"Showing rows {start_idx + 1}–{end_idx} of {len(filtered_df)}")
        
        # Use st.dataframe with custom column config for images
        column_config = {}
        if 'Structure' in display_df.columns:
            column_config['Structure'] = st.column_config.ImageColumn("Structure", width="small")
        if 'clean_smiles' in display_df.columns:
            column_config['clean_smiles'] = st.column_config.TextColumn("SMILES", width="medium")
        
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config=column_config,
            height=500
        )
        
        # Export buttons
        st.markdown("---")
        st.subheader("📥 Export Filtered Data")
        
        export_cols = st.columns(5)
        export_formats = ['csv', 'excel', 'json', 'tsv', 'sdf']
        export_schemas = ['chemist', 'ml', 'modeling', 'minimal', 'full']
        
        with export_cols[0]:
            export_fmt = st.selectbox("Format", export_formats, index=0)
        with export_cols[1]:
            export_schema = st.selectbox("Schema", export_schemas, index=0)
        
        # Generate exports on button click
        if st.button("📥 Prepare Download", type="primary"):
            try:
                if export_fmt == 'csv':
                    import io
                    buf = io.StringIO()
                    export_curated(filtered_df, buf, format='csv', schema=export_schema)
                    st.download_button(
                        "⬇️ Download CSV",
                        buf.getvalue(),
                        file_name=f"filtered_{export_schema}.csv",
                        mime="text/csv"
                    )
                elif export_fmt == 'json':
                    import io
                    buf = io.StringIO()
                    export_curated(filtered_df, buf, format='json', schema=export_schema)
                    st.download_button(
                        "⬇️ Download JSON",
                        buf.getvalue(),
                        file_name=f"filtered_{export_schema}.json",
                        mime="application/json"
                    )
                elif export_fmt == 'tsv':
                    import io
                    buf = io.StringIO()
                    export_curated(filtered_df, buf, format='tsv', schema=export_schema)
                    st.download_button(
                        "⬇️ Download TSV",
                        buf.getvalue(),
                        file_name=f"filtered_{export_schema}.tsv",
                        mime="text/tab-separated-values"
                    )
                elif export_fmt == 'excel':
                    import io
                    buf = io.BytesIO()
                    export_curated(filtered_df, buf, format='excel', schema=export_schema)
                    st.download_button(
                        "⬇️ Download Excel",
                        buf.getvalue(),
                        file_name=f"filtered_{export_schema}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                elif export_fmt == 'sdf':
                    if HAS_DRAW:
                        import io
                        buf = io.StringIO()
                        export_curated(filtered_df, buf, format='sdf', schema=export_schema)
                        st.download_button(
                            "⬇️ Download SDF",
                            buf.getvalue(),
                            file_name=f"filtered_{export_schema}.sdf",
                            mime="chemical/x-mdl-sdfile"
                        )
                    else:
                        st.warning("SDF export requires RDKit Draw (not available on this platform). Use CLI for SDF.")
                else:
                    st.info(f"For {export_fmt.upper()}, use CLI: `python -m scripts.curate_cli --export-formats {export_fmt} ...`")
            except Exception as e:
                st.error(f"Export error: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**ChEMBL Curation Pipeline** | "
        f"Data: {selected_file.name} | "
        f"Records: {len(df):,} | "
        f"Filtered: {len(filtered_df):,} | "
        "Built with Streamlit, RDKit, Plotly"
    )


if __name__ == "__main__":
    main()
