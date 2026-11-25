/** Hash-based client router and page registry. */

export const routes = [
  {
    id: "playground",
    path: "/playground",
    title: "Playground",
    subtitle: "Generate and audit an abstractive summary.",
    icon: "play",
    group: "Studio",
    load: () => import("./pages/playground.js"),
  },
  {
    id: "evaluation",
    path: "/evaluation",
    title: "Evaluation",
    subtitle: "ROUGE, BERTScore and factual-consistency reports.",
    icon: "chart",
    group: "Studio",
    load: () => import("./pages/evaluation.js"),
  },
  {
    id: "experiments",
    path: "/experiments",
    title: "Vocabulary Sharing",
    subtitle: "Objective 2 — quantifying the effect of a shared subword vocabulary.",
    icon: "flask",
    group: "Research",
    load: () => import("./pages/experiments.js"),
  },
  {
    id: "training",
    path: "/training",
    title: "Training",
    subtitle: "Launch and monitor IndicBART fine-tuning jobs.",
    icon: "cpu",
    group: "Research",
    load: () => import("./pages/training.js"),
  },
  {
    id: "datasets",
    path: "/datasets",
    title: "Datasets",
    subtitle: "Bundled samples, IndicNLG and CNN/DailyMail.",
    icon: "layers",
    group: "Reference",
    load: () => import("./pages/datasets.js"),
  },
  {
    id: "about",
    path: "/about",
    title: "About the project",
    subtitle: "Architecture, objectives and metrics.",
    icon: "book",
    group: "Reference",
    load: () => import("./pages/about.js"),
  },
];

export function currentRoute() {
  const hash = location.hash.replace(/^#/, "") || "/playground";
  const clean = hash.split("?")[0];
  return (
    routes.find((route) => route.path === clean) ||
    routes.find((route) => clean.startsWith(route.path + "/")) ||
    routes[0]
  );
}

export function navigate(path) {
  if (location.hash === `#${path}`) return;
  location.hash = path;
}
