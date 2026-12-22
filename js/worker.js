/* Keep the three Adam fits off the UI thread. */
importScripts('fit.js');
onmessage = ({data: {src, target, focal}}) => postMessage(ReView.fit(src, target, focal));
