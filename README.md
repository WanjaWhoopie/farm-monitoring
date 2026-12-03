![Block diagram: clevSMS sends a request to the httpSMS API, which wakes an Android phone through Google FCM. The phone sends the SMS through the operator's SMS centre to the recipient.](docs/block-diagram.png)

# clevSMS: SMS Gateway Console

A React and TypeScript web console for sending and testing SMS through an Android phone, powered by the [httpSMS](https://httpsms.com) API.

In the diagram, solid lines move the message along and dashed lines are replies or status reports. See [guide.pdf](guide.pdf) for a full explanation.

## Getting started

You need Node.js, an httpSMS API key, and an Android phone with a SIM card set up in httpSMS.

```bash
npm install
npm run dev
```

Open the URL shown in the terminal, click **Configure API**, then enter your API key and the gateway phone's number.

## Good to know

- **"Sent" means accepted by httpSMS**, not delivered. Check the recipient's phone to confirm delivery.
- **The API key is stored in your browser's local storage.** This suits a demo. For production, keep the key on your own server.
