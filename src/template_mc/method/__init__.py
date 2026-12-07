"""The method's maths: adaptive windows, the feature tree, pseudogroup profiles, the template step, the embeddings
and the technical correction. Arrays and tables in, arrays and tables out: no files, no stages (stages.py calls these)."""
from template_mc.method import correction, embedding, profiles, templates, tree, windows

__all__ = ["correction", "embedding", "profiles", "templates", "tree", "windows"]
