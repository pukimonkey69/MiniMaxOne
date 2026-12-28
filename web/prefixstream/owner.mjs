// Load once for all five UI modules. Do not register duplicate extensions
// when an existing PrefixStream installation owns the node IDs and routes.
import { app as comfyApp } from '../../../scripts/app.js';
import { api } from '../../../scripts/api.js';
let enabled = false;
try {
    const response = await api.fetchApi('/minimax_one/prefixstream/status', {cache: 'no-store'});
    enabled = response.ok && (await response.json()).enabled === true;
} catch (error) {
    console.warn('MiniMax One: PrefixStream registration unavailable', error);
}
export const app = enabled ? comfyApp : {registerExtension() {}};
