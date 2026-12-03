(() => {
  const state = {
    activeIndustry: "All",
    activeGenre: "All",
    navQuery: "",
    seedMovie: null,
    personalView: false,
  };

  const elements = {
    brandReset: document.getElementById("brandReset"),
    navSearchInput: document.getElementById("navSearchInput"),
    similarSearchInput: document.getElementById("similarSearchInput"),
    clearSeedBtn: document.getElementById("clearSeedBtn"),
    autocompleteList: document.getElementById("autocompleteList"),
    industryTabs: document.getElementById("industryTabs"),
    featuredCard: document.getElementById("featuredCard"),
    viewStatusLabel: document.getElementById("viewStatusLabel"),
    quickGenreTags: document.getElementById("quickGenreTags"),
    genreSelect: document.getElementById("genreSelect"),
    becauseBanner: document.getElementById("becauseBanner"),
    discoveryFeed: document.getElementById("discoveryFeed"),
    drawerBackdrop: document.getElementById("drawerBackdrop"),
    drawerCloseBtn: document.getElementById("drawerCloseBtn"),
    drawerBody: document.getElementById("drawerBody"),
    moreLikeSection: document.getElementById("moreLikeSection"),
    moreLikeRow: document.getElementById("moreLikeRow"),
  };

  const pending = new Map();
  function cancelRequest(key) {
    pending.get(key)?.abort();
    pending.delete(key);
  }
  async function fetchLatest(key, url, options = {}) {
    cancelRequest(key);
    const controller = new AbortController();
    pending.set(key, controller);
    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      const data = await response.json();
      return pending.get(key) === controller ? data : null;
    } catch (error) {
      if (error.name === "AbortError" || pending.get(key) !== controller) return null;
      if (key === "drawer") {
        elements.drawerBody.textContent = "Unable to load film details. Please try again.";
      } else if (key === "autocomplete") {
        elements.autocompleteList.textContent = "Search unavailable. Please try again.";
        elements.autocompleteList.classList.remove("hidden");
      } else {
        renderGrid([], "Unable to load films. Please try again.");
      }
      return null;
    }
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text ?? "";
    return div.innerHTML.replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function debounce(fn, delay = 200) {
    let timer;
    return (...args) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), delay);
    };
  }

  function buildPosterImg(movie, className) {
    const img = document.createElement("img");
    img.className = className;
    img.src = movie.poster_url || `/api/poster/${movie.id}`;
    img.alt = `${movie.title} poster`;
    img.loading = "lazy";
    img.onerror = () => {
      if (!img.dataset.fallbackApplied) {
        img.dataset.fallbackApplied = "1";
        img.src = `/api/poster/${movie.id}?fallback=1`;
      }
    };
    return img;
  }

  function formatCardMetadata(movie) {
    const parts = [String(movie.year)];
    if (movie.director) parts.push(movie.director);
    if (movie.primary_genre) parts.push(movie.primary_genre);
    return parts.join(" • ");
  }

  function formatScoreLabel(movie) {
    if (movie.match_pct !== null && movie.match_pct !== undefined) {
      return `Similarity ${movie.match_pct}/100`;
    }
    return movie.rating == null ? "Not rated" : `★ ${Number(movie.rating).toFixed(1)}`;
  }

  function buildMovieCard(movie) {
    const card = document.createElement("article");
    card.className = "movie-card";
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", `Open details for ${movie.title}`);

    const frame = document.createElement("div");
    frame.className = "poster-frame";
    frame.appendChild(buildPosterImg(movie, "poster-img"));

    const titleEl = document.createElement("h3");
    titleEl.className = "card-title";
    titleEl.textContent = movie.title;

    const metaLine = document.createElement("div");
    metaLine.className = "card-meta-line";

    const metaText = document.createElement("span");
    metaText.className = "card-meta-text";
    metaText.textContent = formatCardMetadata(movie);

    const scoreEl = document.createElement("span");
    scoreEl.className = "card-score";
    scoreEl.textContent = formatScoreLabel(movie);

    metaLine.appendChild(metaText);
    metaLine.appendChild(scoreEl);

    card.appendChild(frame);
    card.appendChild(titleEl);
    card.appendChild(metaLine);
    if (movie.explanation) {
      const why = document.createElement("p");
      why.className = "recommendation-reason";
      why.textContent = movie.explanation;
      card.appendChild(why);
      const details = document.createElement("p");
      details.className = "taste-note";
      details.textContent = `Content ${movie.components.content.toFixed(2)} · Audience ${movie.components.collaborative.toFixed(2)}`;
      card.appendChild(details);
    }

    const openHandler = () => openDrawer(movie.id);
    card.addEventListener("click", openHandler);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openHandler();
      }
    });
    return card;
  }

  function renderGrid(movies, emptyMessage = "No films matched your current selection.") {
    elements.discoveryFeed.innerHTML = "";
    if (!movies.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = emptyMessage;
      elements.discoveryFeed.appendChild(empty);
      return;
    }

    const grid = document.createElement("div");
    grid.className = "movie-grid";
    movies.forEach((m) => grid.appendChild(buildMovieCard(m)));
    elements.discoveryFeed.appendChild(grid);
  }

  function renderHomeSections(sections) {
    elements.discoveryFeed.innerHTML = "";
    sections.forEach((sec) => {
      if (!sec.movies || !sec.movies.length) return;

      const wrapper = document.createElement("div");
      wrapper.className = "curated-row-section";

      const header = document.createElement("div");
      header.className = "row-header";

      const title = document.createElement("h2");
      title.className = "row-title";
      title.textContent = sec.title;

      const viewAll = document.createElement("button");
      viewAll.type = "button";
      viewAll.className = "row-action";
      viewAll.textContent = "Browse all →";
      viewAll.addEventListener("click", () => {
        setIndustryFilter(sec.industry);
        if (sec.title.includes("Thrillers")) {
          setGenreFilter("Thriller");
        } else {
          setGenreFilter("All");
        }
        refreshDiscovery();
      });

      header.appendChild(title);
      header.appendChild(viewAll);

      const grid = document.createElement("div");
      grid.className = "movie-grid";
      sec.movies.slice(0, 4).forEach((m) => grid.appendChild(buildMovieCard(m)));

      wrapper.appendChild(header);
      wrapper.appendChild(grid);
      elements.discoveryFeed.appendChild(wrapper);
    });
  }

  function renderFeaturedCard(featured) {
    if (!featured) return;
    elements.featuredCard.innerHTML = `
      <div class="featured-label">
        <span>Editor&rsquo;s Pick</span>
        <span class="featured-rating">${formatScoreLabel(featured)}</span>
      </div>
      <div class="featured-grid">
        <img class="featured-poster" id="featuredPosterImg" src="${escapeHtml(featured.poster_url)}" alt="${escapeHtml(featured.title)} poster" />
        <div>
          <h2 class="featured-title" id="featuredTitleEl">${escapeHtml(featured.title)}</h2>
          <div class="featured-meta">${escapeHtml(formatCardMetadata(featured))}</div>
          <p class="featured-note">${escapeHtml(featured.critic_note || "")}</p>
          <button type="button" class="featured-cta" id="featuredSimilarBtn">Find similar films &rarr;</button>
        </div>
      </div>
    `;

    const posterEl = document.getElementById("featuredPosterImg");
    if (posterEl) {
      posterEl.onerror = () => {
        if (!posterEl.dataset.fallbackApplied) {
          posterEl.dataset.fallbackApplied = "1";
          posterEl.src = `/api/poster/${featured.id}?fallback=1`;
        }
      };
      posterEl.addEventListener("click", () => openDrawer(featured.id));
    }
    const titleEl = document.getElementById("featuredTitleEl");
    if (titleEl) {
      titleEl.addEventListener("click", () => openDrawer(featured.id));
    }
    const ctaBtn = document.getElementById("featuredSimilarBtn");
    if (ctaBtn) {
      ctaBtn.addEventListener("click", () => loadSimilarToMovie(featured));
    }
  }

  function renderBecauseBanner(seed) {
    if (!seed) {
      elements.becauseBanner.classList.add("hidden");
      elements.becauseBanner.innerHTML = "";
      return;
    }
    const genresLine = (seed.genres || []).join(" • ");
    elements.becauseBanner.innerHTML = `
      <div class="because-left">
        <img class="because-poster" src="${escapeHtml(seed.poster_url)}" alt="${escapeHtml(seed.title)} poster" />
        <div>
          <div class="because-kicker">Based on your selected film</div>
          <h2 class="because-title">${escapeHtml(seed.title)}</h2>
          <div class="because-meta">${escapeHtml(String(seed.year))}${seed.director ? ` • ${escapeHtml(seed.director)}` : ""}${genresLine ? ` • ${escapeHtml(genresLine)}` : ""}</div>
        </div>
      </div>
      <button type="button" class="clear-btn" id="bannerClearBtn">Back to programmes</button>
    `;
    elements.becauseBanner.classList.remove("hidden");
    const clr = document.getElementById("bannerClearBtn");
    if (clr) {
      clr.addEventListener("click", clearSeedSelection);
    }
  }

  function setIndustryFilter(industry) {
    state.activeIndustry = industry;
    elements.industryTabs.querySelectorAll(".tab-link").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.industry === industry);
    });
  }

  function setGenreFilter(genre) {
    state.activeGenre = genre;
    elements.genreSelect.value = genre;
    elements.quickGenreTags.querySelectorAll(".tag-btn").forEach((tag) => {
      tag.classList.toggle("active", tag.dataset.genre === genre);
    });
  }

  function clearSeedSelection() {
    cancelRequest("autocomplete");
    elements.autocompleteList.classList.add("hidden");
    state.seedMovie = null;
    state.personalView = false;
    elements.similarSearchInput.value = "";
    elements.clearSeedBtn.classList.add("hidden");
    renderBecauseBanner(null);
    refreshDiscovery();
  }

  async function refreshDiscovery() {
    if (state.seedMovie) {
      await loadSimilarToMovie(state.seedMovie);
      return;
    }

    renderBecauseBanner(null);

    // Show curated horizontal sections on default home view
    if (
      state.activeIndustry === "All" &&
      state.activeGenre === "All" &&
      !state.navQuery
    ) {
      elements.viewStatusLabel.textContent = "Curated Programmes";
      const data = await fetchLatest("discovery", "/api/home");
      if (!data) return;
      renderFeaturedCard(data.featured);
      renderHomeSections(data.sections || []);
      return;
    }

    const parts = [];
    if (state.activeIndustry !== "All") parts.push(state.activeIndustry);
    if (state.activeGenre !== "All") parts.push(state.activeGenre);
    if (state.navQuery) parts.push(`"${state.navQuery}"`);
    elements.viewStatusLabel.textContent = parts.join(" · ") || "Catalogue";

    const params = new URLSearchParams({
      industry: state.activeIndustry,
      genre: state.activeGenre,
      q: state.navQuery,
      limit: "16",
    });
    const data = await fetchLatest("discovery", `/api/movies?${params.toString()}`);
    if (!data) return;
    renderGrid(data.movies || []);
  }

  async function loadSimilarToMovie(movie) {
    cancelRequest("autocomplete");
    state.seedMovie = movie;
    elements.similarSearchInput.value = `${movie.title} (${movie.year})`;
    elements.clearSeedBtn.classList.remove("hidden");
    elements.autocompleteList.classList.add("hidden");
    elements.viewStatusLabel.textContent = `Recommended for ${movie.title}`;

    state.personalView = false;
    await loadRecommendations([movie.id], movie);
  }

  async function loadRecommendations(ids, seed = null) {
    const mode = document.getElementById("tasteMode").value;
    const label = {content: "Movie content", collaborative: "Audience tastes", hybrid: "Hybrid"}[mode];
    elements.viewStatusLabel.textContent = `${label} · ${seed ? seed.title : "Your favourites"}`;
    renderBecauseBanner(seed);
    elements.discoveryFeed.textContent = "Updating recommendations…";
    document.getElementById("tasteStatus").textContent = `Calculating ${label.toLowerCase()} recommendations…`;
    const data = await fetchLatest("discovery", "/api/personalized", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({liked_ids: ids, mode, genre: state.activeGenre, industry: state.activeIndustry})
    });
    if (!data) return;
    renderGrid(data.movies);
    const message = data.fallback === "popularity"
      ? "No favourites selected — all modes use popularity. Add a film first."
      : data.fallback === "content"
      ? `${label} requested, but these films have no usable audience overlap. Using content instead; results can match content mode.`
      : `${label} applied. Content ${Math.round(data.weights.content*100)}% · Audience ${Math.round(data.weights.collaborative*100)}% · Popularity ${Math.round(data.weights.popularity*100)}%.`;
    document.getElementById("tasteStatus").textContent = message;
    // Keep the effective method visible beside the results, including when scrolled down.
    const notice = document.createElement("p");
    notice.className = "recommendation-notice";
    notice.setAttribute("role", "status");
    notice.textContent = message;
    elements.discoveryFeed.prepend(notice);
  }

  async function updateAutocomplete(query) {
    cancelRequest("autocomplete");
    const trimmed = query.trim();
    if (!trimmed) {
      elements.autocompleteList.classList.add("hidden");
      elements.autocompleteList.innerHTML = "";
      return;
    }

    const data = await fetchLatest("autocomplete", `/api/search?q=${encodeURIComponent(trimmed)}&limit=8`);
    if (!data) return;
    const results = data.results || [];

    elements.autocompleteList.innerHTML = "";
    if (!results.length) {
      elements.autocompleteList.classList.add("hidden");
      return;
    }

    results.forEach((film) => {
      const li = document.createElement("li");
      li.className = "autocomplete-item";
      li.setAttribute("role", "option");
      li.innerHTML = `
        <span class="autocomplete-title">${escapeHtml(film.title)}</span>
        <span class="autocomplete-meta">${escapeHtml(String(film.year))} · ${escapeHtml(film.primary_genre)} · ${escapeHtml(film.industry)}</span>
      `;
      li.addEventListener("click", () => loadSimilarToMovie(film));
      elements.autocompleteList.appendChild(li);
    });

    elements.autocompleteList.classList.remove("hidden");
  }

  async function openDrawer(movieId) {
    elements.drawerBackdrop.classList.remove("hidden");
    document.body.style.overflow = "hidden";
    elements.drawerBody.innerHTML = `<p style="color:#5c5a55;">Loading dossier...</p>`;
    elements.moreLikeRow.innerHTML = "";

    const film = await fetchLatest("drawer", `/api/movie/${movieId}`);
    if (!film) return;
    const genresLine = (film.genres || []).join(" • ");

    const credits = [];
    if (film.director) credits.push(`<div><strong>Director:</strong> ${escapeHtml(film.director)}</div>`);
    if (film.cast) credits.push(`<div><strong>Cast:</strong> ${escapeHtml(film.cast)}</div>`);
    if (film.runtime) credits.push(`<div><strong>Runtime:</strong> ${escapeHtml(film.runtime)}</div>`);

    elements.drawerBody.innerHTML = "";
    const topWrap = document.createElement("div");
    topWrap.className = "drawer-top";
    topWrap.appendChild(buildPosterImg(film, "drawer-poster"));

    const info = document.createElement("div");
    info.innerHTML = `
      <h2 id="drawerTitle" class="drawer-title">${escapeHtml(film.title)}</h2>
      <div class="drawer-meta">${escapeHtml(String(film.year))}${genresLine ? ` • ${escapeHtml(genresLine)}` : ""}</div>
      <span class="drawer-score">${escapeHtml(film.badge)}</span>
    `;
    topWrap.appendChild(info);
    elements.drawerBody.appendChild(topWrap);

    const synopsis = document.createElement("p");
    synopsis.className = "drawer-synopsis";
    synopsis.textContent = film.synopsis || "";
    elements.drawerBody.appendChild(synopsis);

    if (credits.length) {
      const creditBox = document.createElement("div");
      creditBox.className = "drawer-credits";
      creditBox.innerHTML = credits.join("");
      elements.drawerBody.appendChild(creditBox);
    }

    const cta = document.createElement("button");
    cta.type = "button";
    cta.className = "drawer-cta";
    cta.textContent = "More like this →";
    cta.addEventListener("click", () => {
      closeDrawer();
      loadSimilarToMovie(film);
    });
    elements.drawerBody.appendChild(cta);
    const favourite = document.createElement("button");
    favourite.type = "button";
    favourite.className = "drawer-cta";
    const updateLabel = () => { favourite.textContent = favourites.some(item => item.id === film.id) ? "Remove from favourites" : "Add to my favourites +"; };
    updateLabel();
    favourite.addEventListener("click", () => {
      if (favourites.some(item => item.id === film.id)) favourites = favourites.filter(item => item.id !== film.id);
      else if (favourites.length < 20) favourites.push({id: film.id, title: film.title});
      else { favourite.textContent = "20 favourites selected — remove one first"; return; }
      saveFavourites(); updateLabel();
    });
    elements.drawerBody.appendChild(favourite);

    const more = film.more_like_this || [];
    elements.moreLikeSection.classList.toggle("hidden", more.length === 0);
    more.forEach((rel) => {
      const mini = document.createElement("div");
      mini.className = "mini-card";
      mini.appendChild(buildPosterImg(rel, "mini-poster"));

      const miniTitle = document.createElement("div");
      miniTitle.className = "mini-title";
      miniTitle.textContent = rel.title;
      mini.appendChild(miniTitle);

      mini.addEventListener("click", () => openDrawer(rel.id));
      elements.moreLikeRow.appendChild(mini);
    });
  }

  function closeDrawer() {
    cancelRequest("drawer");
    elements.drawerBackdrop.classList.add("hidden");
    document.body.style.overflow = "";
  }

  elements.navSearchInput.addEventListener("input", () => cancelRequest("discovery"));
  elements.similarSearchInput.addEventListener("input", () => cancelRequest("autocomplete"));

  // Event Listeners
  elements.brandReset.addEventListener("click", (e) => {
    e.preventDefault();
    state.seedMovie = null;
    state.personalView = false;
    state.navQuery = "";
    elements.navSearchInput.value = "";
    elements.similarSearchInput.value = "";
    elements.clearSeedBtn.classList.add("hidden");
    setIndustryFilter("All");
    setGenreFilter("All");
    refreshDiscovery();
  });

  elements.navSearchInput.addEventListener(
    "input",
    debounce((e) => {
      state.seedMovie = null;
    state.personalView = false;
      elements.similarSearchInput.value = "";
      elements.clearSeedBtn.classList.add("hidden");
      state.navQuery = e.target.value.trim();
      refreshDiscovery();
    }, 220)
  );

  elements.similarSearchInput.addEventListener(
    "input",
    debounce((e) => {
      updateAutocomplete(e.target.value);
    }, 180)
  );

  elements.clearSeedBtn.addEventListener("click", clearSeedSelection);

  elements.industryTabs.addEventListener("click", (e) => {
    const tab = e.target.closest(".tab-link");
    if (!tab) return;
    state.seedMovie = null;
    state.personalView = false;
    elements.similarSearchInput.value = "";
    elements.clearSeedBtn.classList.add("hidden");
    setIndustryFilter(tab.dataset.industry || "All");
    refreshDiscovery();
  });

  elements.quickGenreTags.addEventListener("click", (e) => {
    const tag = e.target.closest(".tag-btn");
    if (!tag) return;
    state.seedMovie = null;
    state.personalView = false;
    elements.similarSearchInput.value = "";
    elements.clearSeedBtn.classList.add("hidden");
    setGenreFilter(tag.dataset.genre || "All");
    refreshDiscovery();
  });

  elements.genreSelect.addEventListener("change", (e) => {
    state.seedMovie = null;
    state.personalView = false;
    elements.similarSearchInput.value = "";
    elements.clearSeedBtn.classList.add("hidden");
    setGenreFilter(e.target.value || "All");
    refreshDiscovery();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest("#selectorBox")) {
      cancelRequest("autocomplete");
      elements.autocompleteList.classList.add("hidden");
    }
  });

  elements.drawerCloseBtn.addEventListener("click", closeDrawer);
  elements.drawerBackdrop.addEventListener("click", (e) => {
    if (e.target === elements.drawerBackdrop) {
      closeDrawer();
    }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !elements.drawerBackdrop.classList.contains("hidden")) {
      closeDrawer();
    }
  });

  let favourites = [];
  try {
    const saved = JSON.parse(localStorage.getItem("matinee-favourites") || "[]");
    if (Array.isArray(saved)) favourites = saved.filter(item => item && Number.isInteger(item.id) && typeof item.title === "string").slice(0, 20);
  } catch (_) { /* Storage can be disabled in private browsers. */ }
  function saveFavourites() {
    try { localStorage.setItem("matinee-favourites", JSON.stringify(favourites)); } catch (_) {}
    const chips = document.getElementById("tasteChips");
    chips.replaceChildren();
    favourites.forEach(movie => {
      const chip = document.createElement("button");
      chip.className = "tag-btn";
      chip.textContent = `${movie.title} ×`;
      chip.setAttribute("aria-label", `Remove ${movie.title} from favourites`);
      chip.addEventListener("click", () => { favourites = favourites.filter(item => item.id !== movie.id); saveFavourites(); });
      chips.appendChild(chip);
    });
    if (state.personalView) loadRecommendations(favourites.map(movie => movie.id));
  }
  document.getElementById("tasteClear").addEventListener("click", () => { favourites = []; saveFavourites(); });
  document.getElementById("tasteRecommend").addEventListener("click", async () => {
    state.seedMovie = null;
    state.personalView = true;
    cancelRequest("autocomplete");
    elements.autocompleteList.classList.add("hidden");
    elements.similarSearchInput.value = "";
    elements.clearSeedBtn.classList.add("hidden");
    await loadRecommendations(favourites.map(movie => movie.id));
  });
  document.getElementById("tasteMode").addEventListener("change", async () => {
    if (state.seedMovie) await loadSimilarToMovie(state.seedMovie);
    else {
      state.personalView = true;
      await loadRecommendations(favourites.map(movie => movie.id));
    }
  });
  saveFavourites();

  // Initial load
  (async () => {
    await refreshDiscovery();
  })();
})();
