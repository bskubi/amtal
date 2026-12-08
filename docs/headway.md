# The method's headway

Open `headway/AMTAL.html` in a browser to see the whole method as one diagram. Read it when you want to know what each stage computes without reading the code.

The page is a computation graph drawn by [headway](https://github.com/bskubi/headway) (0.13 or later). Each stage is a step, shown with:

- its equation;
- its inputs and outputs;
- its settings at their defaults;
- the code it points to.

The page describes the method, not a run, so it carries no results. A sweep's results go in its atlas (see [The atlas: a sweep in headway](atlas.md)).

Build the page again after you change the method or its spec. This needs the `headway` extra.

```
bash headway/build.sh
```

Details:

- The page is built from `amtal.spec.graphspec`, the same spec the atlas builds each run's version from.
- Before the build, `headway check` checks the spec against the code. Every code reference must resolve and every equation check must pass.
- `headway/AMTAL.json` is the same version as the page. Keep it to compare with a later version, using `headway build ... --compare headway/AMTAL.json` or `headway diff`.
- The page loads its maths and graph libraries from CDNs.
- The page's ✎ links open the spec on the machine that built it.
