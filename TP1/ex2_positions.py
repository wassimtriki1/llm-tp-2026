import plotly.express as px
from sklearn.decomposition import PCA
from transformers import GPT2Model

model = GPT2Model.from_pretrained("gpt2")

# The learned position embeddings: one vector per position
position_embeddings = model.wpe.weight

print("Shape position embeddings:", position_embeddings.size())
print("n_embd:", model.config.n_embd)
print("n_positions:", model.config.n_positions)


def plot_positions(n, filename):
    positions = position_embeddings[:n].detach().cpu().numpy()
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(positions)
    fig = px.scatter(
        x=reduced[:, 0],
        y=reduced[:, 1],
        text=[str(i) for i in range(len(reduced))],
        color=list(range(len(reduced))),
        title=f"GPT-2 positional encodings (PCA, positions 0-{n})",
        labels={"x": "PCA 1", "y": "PCA 2"},
    )
    fig.write_html(filename)
    print("Saved", filename, "| variance explained:", pca.explained_variance_ratio_.round(3))


plot_positions(50, "TP1/positions_50.html")
plot_positions(200, "TP1/positions_200.html")
