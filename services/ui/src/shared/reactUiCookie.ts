export const REACT_UI_COOKIE = 'hail_react_ui_trial';

// `cookieAttrs` must match the attributes the cookie was set with (domain, path), or the browser won't clear it.
export function disableReactUi(cookieAttrs: string) {
  document.cookie = `${REACT_UI_COOKIE}=; max-age=0; ${cookieAttrs}`;
  location.reload();
}
