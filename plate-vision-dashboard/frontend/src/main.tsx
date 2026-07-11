import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { ConfigProvider } from 'antd'
import App from './App.tsx'
import './index.css'

const theme = {
  token: {
    colorPrimary: '#00d4ff',
    colorBgContainer: '#141b2d',
    colorBgElevated: '#1a2332',
    colorBorder: '#1f2937',
    colorText: '#e0e6ed',
    colorTextSecondary: '#8b949e',
    borderRadius: 8,
  },
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <BrowserRouter>
      <ConfigProvider theme={theme}>
        <App />
      </ConfigProvider>
    </BrowserRouter>
  </React.StrictMode>,
)
