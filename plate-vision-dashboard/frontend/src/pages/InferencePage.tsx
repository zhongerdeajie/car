"""
智慧车牌识别系统 — 增强版前端
单图识别 + 批量识别 + 违章看板 + 视频流管理 + 历史记录
"""

import React, { useState, useRef, useEffect, useCallback } from 'react'
import {
  UploadOutlined, ScanOutlined, CarOutlined, HistoryOutlined,
  ClearOutlined, DeleteOutlined, FileExcelOutlined, CameraOutlined,
  VideoCameraOutlined, WarningOutlined, ThunderboltOutlined,
  EyeOutlined, CheckCircleOutlined, CloseCircleOutlined,
  BarChartOutlined, SettingOutlined, ReloadOutlined,
} from '@ant-design/icons'
import { Button, message, Tag, Tabs, Progress, Empty, Tooltip, Statistic, Row, Col, Card, Table, Badge, Switch, Input, Modal, Form, Select, Space, Typography, Divider, Descriptions } from 'antd'
import * as XLSX from 'xlsx'
import axios from 'axios'
import './App.css'

const { Title, Text } = Typography

const API_BASE = 'http://localhost:8002'
const HISTORY_KEY = 'lpr-history'
const MAX_HISTORY = 200

const COLOR_MAP: Record<string, string> = { '蓝牌': 'blue', '黄牌': 'gold', '绿牌': 'green', '白牌': 'default', '未知': 'default' }
const VIOLATION_COLOR_MAP: Record<string, string> = {
  '超速行驶': 'red', '占用应急车道': 'orange', '不按导向车道行驶': 'orange',
  '违规变道': 'orange', '车牌遮挡/污损': 'yellow', '未保持安全车距': 'orange',
  '逆行': 'red', '无牌车辆': 'red', '疑似假牌': 'red',
}

interface Detection {
  x1: number; y1: number; y2: number; x2: number
  confidence: number; plate_number?: string; plate_color?: string
  filename?: string; final_confidence?: number; quality_score?: number
  is_quality_acceptable?: boolean; lm_corrections?: any[]
  plate_type?: string; recognition_confidence?: number; source?: string
}

interface HistoryRecord {
  id: number; plate_number: string; confidence: number
  plate_color: string; timestamp: string; thumbnail: string
  original_filename?: string; plate_type?: string; quality_score?: number
}

interface BatchResult extends Detection { filename: string; thumbnail: string }

interface ViolationRecord {
  id: number; violation_type: string; plate_number: string
  confidence: number; timestamp: string; stream_id: string
  channel_id: string; speed?: number; speed_limit?: number
  description: string; is_confirmed: boolean
}

interface StreamInfo { running: boolean; channel: string; source: string }

const InferencePage: React.FC = () => {
  const [previewImage, setPreviewImage] = useState<string | null>(null)
  const [detections, setDetections] = useState<Detection[]>([])
  const [isDetecting, setIsDetecting] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const batchInputRef = useRef<HTMLInputElement>(null)

  const [history, setHistory] = useState<HistoryRecord[]>([])
  const [activeTab, setActiveTab] = useState<string>('single')
  const [batchFiles, setBatchFiles] = useState<File[]>([])
  const [batchResults, setBatchResults] = useState<BatchResult[]>([])
  const [batchProgress, setBatchProgress] = useState({ current: 0, total: 0 })
  const [isBatchProcessing, setIsBatchProcessing] = useState(false)

  const [violations, setViolations] = useState<ViolationRecord[]>([])
  const [violationStats, setViolationStats] = useState<Record<string, number>>({})
  const [violationTab, setViolationTab] = useState<string>('list')

  const [streams, setStreams] = useState<Record<string, StreamInfo>>({})
  const [showAddStream, setShowAddStream] = useState(false)
  const streamForm = Form.useForm()[0]

  const [systemHealth, setSystemHealth] = useState<any>(null)
  const [showSettings, setShowSettings] = useState(false)
  const [settings, setSettings] = useState({ qualityFilter: true, lmCorrection: true, tracking: true })

  // ==================== 初始化 ====================
  useEffect(() => {
    const saved = localStorage.getItem(HISTORY_KEY)
    if (saved) { try { setHistory(JSON.parse(saved)) } catch {} }
    loadViolations()
    loadSystemHealth()
    loadStreams()
    const interval = setInterval(() => { loadViolations(); loadSystemHealth(); loadStreams() }, 5000)
    return () => clearInterval(interval)
  }, [])

  // ==================== API ====================
  const loadViolations = async () => {
    try {
      const res = await axios.get(`${API_BASE}/api/violations?limit=50`)
      setViolations(res.data.violations || [])
      const stats: Record<string, number> = {}
      ;(res.data.violations || []).forEach((v: any) => { stats[v.violation_type] = (stats[v.violation_type] || 0) + 1 })
      setViolationStats(stats)
    } catch {}
  }

  const loadSystemHealth = async () => {
    try { const res = await axios.get(`${API_BASE}/health`); setSystemHealth(res.data) } catch {}
  }

  const loadStreams = async () => {
    try { const res = await axios.get(`${API_BASE}/api/streams/status`); setStreams(res.data || {}) } catch {}
  }

  // ==================== 识别逻辑 ====================
  const detectSingleImage = async (file: File): Promise<{ detections: Detection[]; thumb: string }> => {
    const fd = new FormData(); fd.append('file', file)
    const res = await axios.post(`${API_BASE}/api/model/predict`, fd, { headers: { 'Content-Type': 'multipart/form-data' } })
    let data: any; try { data = res.data } catch { throw new Error('响应解析失败') }
    const reader = new FileReader()
    await new Promise<void>(resolve => { reader.onload = () => resolve(); reader.readAsDataURL(file) })
    const dets: Detection[] = Array.isArray(data?.result?.detections) ? data.result.detections.map((d: Detection) => ({ ...d, filename: file.name })) : []
    return { detections: dets, thumb: (reader.result as string) || '' }
  }

  const handleDetect = async () => {
    if (!previewImage || !fileInputRef.current?.files?.[0]) { message.warning('请先上传图片'); return }
    setIsDetecting(true)
    try {
      const file = fileInputRef.current!.files![0]
      const result = await detectSingleImage(file)
      const dets: Detection[] = Array.isArray(result.detections) ? result.detections : []
      setDetections(dets)
      if (dets && dets.length > 0) {
        const plates = dets.filter((d: any) => d?.plate_number && d.plate_number !== '未识别')
        if (plates.length > 0) { message.success(`检测到 ${dets.length} 个车牌`); saveToHistory(plates[0], result.thumb) }
        else message.warning(`检测到 ${dets.length} 个区域但未能识别`)
      } else { message.warning('未检测到车牌') }
    } catch (e: any) { console.error('[detect]', e); message.error(`检测失败: ${e.message || '未知错误'}`) }
    finally { setIsDetecting(false) }
  }

  const handleBatchDetect = async () => {
    if (!batchFiles || batchFiles.length === 0) { message.warning('请先选择图片'); return }
    setIsBatchProcessing(true)
    setBatchProgress({ current: 0, total: batchFiles.length })
    const results: BatchResult[] = []
    for (let i = 0; i < batchFiles.length; i++) {
      try {
        const result = await detectSingleImage(batchFiles[i])
        const dets: Detection[] = Array.isArray(result.detections) ? result.detections : []
        if (dets && dets.length > 0) { results.push({ ...dets[0], filename: batchFiles[i].name, thumbnail: result.thumb || '' }); if (dets[0]?.plate_number && dets[0].plate_number !== '未识别') saveToHistory(dets[0], result.thumb) }
        else results.push({ x1: 0, y1: 0, x2: 0, y2: 0, confidence: 0, plate_number: '未检测到', plate_color: '未知', filename: batchFiles[i].name, thumbnail: result.thumb || '' })
      } catch { results.push({ x1: 0, y1: 0, x2: 0, y2: 0, confidence: 0, plate_number: '失败', plate_color: '未知', filename: batchFiles[i].name, thumbnail: '' }) }
      setBatchProgress({ current: i + 1, total: batchFiles.length })
    }
    setBatchResults(results); setIsBatchProcessing(false)
    const ok = results.filter(r => r?.plate_number && r.plate_number !== '未识别' && r.plate_number !== '失败').length
    message.success(`批量处理完成! 成功 ${ok}/${batchFiles.length}`)
  }

  // ==================== Canvas ====================
  const drawImageWithDetections = useCallback((imgSrc: string, dets: Detection[] = []) => {
    const canvas = canvasRef.current; if (!canvas || !imgSrc) return
    const img = new Image()
    img.onload = () => {
      const maxW = Math.min(img.width, 800), scale = maxW / img.width
      canvas.width = maxW; canvas.height = img.height * scale
      const ctx = canvas.getContext('2d'); if (!ctx) return
      ctx.drawImage(img, 0, 0, maxW, canvas.height)
      dets.forEach((det, i) => {
        const [sx1, sy1, sx2, sy2] = [det.x1 * scale, det.y1 * scale, det.x2 * scale, det.y2 * scale]
        const colors = ['#00ff88', '#00bfff', '#ff6b6b', '#ffd93d']
        const bc = colors[i % 4]
        ctx.strokeStyle = bc; ctx.lineWidth = 3; ctx.strokeRect(sx1, sy1, sx2 - sx1, sy2 - sy1)
        const lines: string[] = []
        if (det.plate_number) lines.push(det.plate_number)
        lines.push(`${(det.confidence * 100).toFixed(1)}%`)
        if (det.plate_color && det.plate_color !== '未知') lines.push(det.plate_color)
        if (det.plate_type && det.plate_type !== '未知') lines.push(det.plate_type)
        const label = lines.join(' | ')
        ctx.font = 'bold 14px Arial'
        const tw = ctx.measureText(label).width + 16, lh = 22 * lines.length + 6
        ctx.fillStyle = `${bc}e6`; ctx.fillRect(sx1, sy1 > lh ? sy1 - lh : sy1, tw, lh)
        ctx.fillStyle = '#000'; ctx.font = 'bold 13px Arial'
        lines.forEach((line, j) => { ctx.fillText(line, sx1 + 8, (sy1 > lh ? sy1 - lh : sy1) + 17 + j * 18) })
      })
    }
    img.src = imgSrc
  }, [])

  useEffect(() => { if (previewImage && activeTab === 'single') drawImageWithDetections(previewImage, detections) }, [previewImage, detections, activeTab, drawImageWithDetections])

  const saveToHistory = useCallback((det: Detection, thumb: string | null) => {
    if (!det.plate_number || det.plate_number === '未识别') return
    const record: HistoryRecord = { id: Date.now(), plate_number: det.plate_number, confidence: det.confidence, plate_color: det.plate_color || '未知', timestamp: new Date().toLocaleString('zh-CN'), thumbnail: thumb || '', original_filename: det.filename || undefined, plate_type: det.plate_type || '未知', quality_score: det.quality_score }
    setHistory(prev => { const updated = [record, ...prev].slice(0, MAX_HISTORY); localStorage.setItem(HISTORY_KEY, JSON.stringify(updated)); return updated })
  }, [])

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]; if (!file) return
    if (!file.type.startsWith('image/')) { message.error('只能上传图片文件!'); return }
    if (file.size / 1024 / 1024 > 20) { message.error('图片大小不能超过 20MB!'); return }
    const reader = new FileReader()
    reader.onload = ev => { setPreviewImage(ev.target?.result as string); setDetections([]) }
    reader.readAsDataURL(file)
  }

  // ==================== 违章看板 ====================
  const violationColumns = [
    { title: '违章类型', dataIndex: 'violation_type', key: 'type', render: (t: string) => <Tag color={VIOLATION_COLOR_MAP[t] || 'default'} icon={<WarningOutlined />}>{t}</Tag> },
    { title: '车牌号', dataIndex: 'plate_number', key: 'plate', render: (t: string) => <Text strong copyable style={{ color: '#00ff88' }}>{t}</Text> },
    { title: '置信度', dataIndex: 'confidence', key: 'conf', render: (c: number) => `${(c * 100).toFixed(1)}%` },
    { title: '车速', dataIndex: 'speed', key: 'speed', render: (s: number) => s ? <Text type={s > 120 ? 'danger' : 'secondary'}>{s.toFixed(1)} km/h</Text> : '-' },
    { title: '描述', dataIndex: 'description', key: 'desc', ellipsis: true },
    { title: '状态', dataIndex: 'is_confirmed', key: 'status', render: (c: boolean) => c ? <Tag color="green" icon={<CheckCircleOutlined />}>已确认</Tag> : <Tag color="orange" icon={<CloseCircleOutlined />}>待审核</Tag> },
    { title: '时间', dataIndex: 'timestamp', key: 'time', render: (t: string) => new Date(t).toLocaleString('zh-CN') },
  ]

  // ==================== 视频流 ====================
  const handleAddStream = async (values: any) => {
    try {
      await axios.post(`${API_BASE}/api/stream/add`, { stream_id: values.stream_id, source: values.source, channel_id: values.channel_id })
      message.success(`视频流 ${values.stream_id} 添加成功`)
      setShowAddStream(false); streamForm.resetFields(); loadStreams()
    } catch (e: any) { message.error(`添加失败: ${e.message}`) }
  }

  const handleRemoveStream = async (streamId: string) => {
    try { await axios.delete(`${API_BASE}/api/stream/${encodeURIComponent(streamId)}`); message.success(`视频流 ${streamId} 已移除`); loadStreams() } catch (e: any) { message.error(`移除失败: ${e.message}`) }
  }

  // ==================== 导出 ====================
  const exportToExcel = () => {
    let data: any[] = []
    if (batchResults.length > 0) { data = batchResults.map(r => ({ '原始文件': r.filename || '-', '车牌号': r.plate_number || '-', '置信度': r.confidence ? `${(r.confidence * 100).toFixed(2)}%` : '-', '车牌颜色': r.plate_color || '-', '车牌类型': r.plate_type || '-' })) }
    else if (violations.length > 0) { data = violations.map(v => ({ '违章类型': v.violation_type, '车牌号': v.plate_number, '车速': v.speed ? `${v.speed.toFixed(1)} km/h` : '-', '描述': v.description, '状态': v.is_confirmed ? '已确认' : '待审核', '时间': v.timestamp })) }
    else if (history.length > 0) { data = history.map(r => ({ '原始文件': r.original_filename || '-', '车牌号': r.plate_number, '置信度': `${(r.confidence * 100).toFixed(2)}%`, '车牌颜色': r.plate_color, '车牌类型': r.plate_type, '时间': r.timestamp })) }
    if (!data.length) { message.warning('没有可导出的数据'); return }
    const ws = XLSX.utils.json_to_sheet(data); const wb = XLSX.utils.book_new(); XLSX.utils.book_append_sheet(wb, ws, '导出数据')
    XLSX.writeFile(wb, `车牌识别_${new Date().toLocaleDateString('zh-CN').replace(/\//g, '-')}.xlsx`)
    message.success(`已导出 ${data.length} 条记录`)
  }

  // ==================== 渲染 ====================
  return (
    <div className="min-h-screen bg-[#0a0f1a] text-white p-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-4">
          <CarOutlined className="text-4xl text-blue-400 mb-1" />
          <Title level={3} style={{ color: '#fff', margin: 0 }}>智慧车牌识别系统</Title>
          <Text type="secondary">双YOLO + CCT V3 + 语言模型纠错 + 车辆追踪 + 违章检测 | v2.0</Text>
          <div className="flex items-center justify-center gap-2 mt-2 flex-wrap">
            <Tag color="green">CCPD2019+CCPD2020</Tag>
            <Tag color="blue">V3 混合版</Tag>
            {systemHealth && <>
              <Tag color={systemHealth.models?.yolo_v3_loaded ? 'green' : 'red'}>{systemHealth.models?.yolo_v3_loaded ? 'V3✓' : 'V3✗'}</Tag>
              <Tag color={systemHealth.models?.yolo_green_loaded ? 'green' : 'red'}>{systemHealth.models?.yolo_green_loaded ? '绿✓' : '绿✗'}</Tag>
              <Tag color="cyan">{Object.keys(streams).filter(k => streams[k]?.running).length} 路视频流</Tag>
            </>}
          </div>
        </div>

        {/* Tabs */}
        <Tabs activeKey={activeTab} onChange={setActiveTab} centered size="large" items={[
          { key: 'single', label: <span><CameraOutlined /> 单图识别</span> },
          { key: 'batch', label: <span><UploadOutlined /> 批量识别{batchResults.length > 0 && <Badge count={batchResults.length} style={{ marginLeft: 4 }} />}</span> },
          { key: 'violations', label: <span><WarningOutlined /> 违章看板{violations.filter(v => !v.is_confirmed).length > 0 && <Badge count={violations.filter(v => !v.is_confirmed).length} style={{ marginLeft: 4, backgroundColor: '#faad14' }} />}</span> },
          { key: 'streams', label: <span><VideoCameraOutlined /> 视频流管理</span> },
          { key: 'history', label: <span><HistoryOutlined /> 历史记录{history.length > 0 && <Tag color="green" className="ml-2">{history.length}</Tag>}</span> },
        ]} />

        {/* ===== 单图识别 ===== */}
        {activeTab === 'single' && (
          <>
            <Card className="bg-[#131a2e] border-gray-700/50 mb-4">
              <input type="file" ref={fileInputRef} onChange={handleFileSelect} accept="image/*" className="hidden" />
              {!previewImage ? (
                <div onClick={() => fileInputRef.current?.click()} className="border-2 border-dashed border-gray-600 rounded-lg p-12 text-center cursor-pointer hover:border-blue-400 hover:bg-blue-400/5 transition-all">
                  <UploadOutlined className="text-5xl text-gray-500 mb-3" />
                  <p className="text-base font-medium">点击或拖拽上传图片</p>
                  <p className="text-xs text-gray-500 mt-1">支持 JPG、PNG、WebP，最大 20MB</p>
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="relative bg-black rounded-lg overflow-hidden flex justify-center min-h-[320px]">
                    <canvas ref={canvasRef} className="max-w-full" style={{ display: 'block' }} />
                  </div>
                  <div className="flex gap-3">
                    <Button type="primary" size="large" icon={<ScanOutlined />} className="flex-1 h-11" onClick={handleDetect} loading={isDetecting}>
                      {isDetecting ? '识别中...' : '开始识别'}
                    </Button>
                    <Button size="large" icon={<ClearOutlined />} className="h-11" onClick={() => { setPreviewImage(null); setDetections([]); if (fileInputRef.current) fileInputRef.current.value = '' }}>重选</Button>
                  </div>
                </div>
              )}
            </Card>
            {detections.length > 0 && (
              <Card className="bg-[#131a2e] border-gray-700/50" title={<><ScanOutlined className="text-green-400" /> 识别结果</>}>
                <Row gutter={[12, 12]}>
                  {detections.map((det, idx) => (
                    <Col span={24} key={idx}>
                      <Card size="small" className="bg-[#0a0f1a] border-gray-700/30">
                        <div>
                          {det.plate_number && det.plate_number !== '未识别' ? (
                            <>
                              <p className="font-mono font-bold text-2xl text-green-400 tracking-wider">{det.plate_number}</p>
                              <div className="flex items-center gap-2 mt-1 flex-wrap">
                                <Text type="secondary" className="text-xs">检测 {(det.confidence * 100).toFixed(2)}%</Text>
                                <Text type="secondary" className="text-xs">识别 {(det.recognition_confidence * 100).toFixed(1)}%</Text>
                                <Text type="secondary" className="text-xs">综合 {(det.final_confidence * 100).toFixed(1)}%</Text>
                                {det.plate_type && <Tag color={det.plate_type === '新能源' ? 'green' : det.plate_type === '特殊车辆' ? 'red' : 'blue'}>{det.plate_type}</Tag>}
                                {det.plate_color && det.plate_color !== '未知' && <Tag color={COLOR_MAP[det.plate_color]}>{det.plate_color}</Tag>}
                                {det.is_quality_acceptable !== undefined && <Tag color={det.is_quality_acceptable ? 'green' : 'red'}>{det.is_quality_acceptable ? '质量合格' : '质量不合格'}</Tag>}
                                {det.lm_corrections && det.lm_corrections.length > 0 && <Tag color="orange">LM修正{det.lm_corrections.length}处</Tag>}
                              </div>
                            </>
                          ) : (
                            <p className="font-medium text-gray-400">车牌 #{idx + 1} — {det.plate_number || '无法识别'} ({(det.confidence * 100).toFixed(1)}%)</p>
                          )}
                        </div>
                      </Card>
                    </Col>
                  ))}
                </Row>
              </Card>
            )}
          </>
        )}

        {/* ===== 批量识别 ===== */}
        {activeTab === 'batch' && (
          <Card className="bg-[#131a2e] border-gray-700/50">
            <input type="file" ref={batchInputRef} onChange={(e) => { const files = Array.from(e.target.files || []); if (!files.length) return; const bad = files.find(f => !f.type.startsWith('image/') || f.size / 1024 / 1024 > 20); if (bad) { message.error(`文件 ${bad.name} 不支持或超过20MB`); return }; setBatchFiles(files); setBatchResults([]) }} accept="image/*" multiple className="hidden" />
            {!batchFiles.length ? (
              <div onClick={() => batchInputRef.current?.click()} className="border-2 border-dashed border-gray-600 rounded-lg p-10 text-center cursor-pointer hover:border-blue-400 hover:bg-blue-400/5 transition-all">
                <UploadOutlined className="text-4xl text-gray-500 mb-2" /><p className="text-base">选择多张图片进行批量识别</p>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-sm text-gray-300">已选择 <strong className="text-blue-400">{batchFiles.length}</strong> 张图片</span>
                  <Space>
                    <Button size="small" onClick={() => batchInputRef.current?.click()}>重新选择</Button>
                    <Button size="small" danger onClick={() => { setBatchFiles([]); setBatchResults([]); if (batchInputRef.current) batchInputRef.current.value = '' }}>清空</Button>
                  </Space>
                </div>
                {isBatchProcessing && (
                  <div className="space-y-2">
                    <Progress percent={Math.round((batchProgress.current / batchProgress.total) * 100)} status="active" strokeColor={{ from: '#108ee9', to: '#87d068' }} />
                    <p className="text-xs text-center text-gray-400">正在处理 {batchProgress.current} / {batchProgress.total} ...</p>
                  </div>
                )}
                <Button type="primary" size="large" icon={<ScanOutlined />} block onClick={handleBatchDetect} loading={isBatchProcessing} disabled={!batchFiles.length} className="h-11">
                  {isBatchProcessing ? `处理中 (${batchProgress.current}/${batchProgress.total})` : '开始批量识别'}
                </Button>
              </div>
            )}
            {batchResults.length > 0 && (
              <div className="mt-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-base font-bold">批量结果 <Tag color="blue">{batchResults.length}</Tag></h3>
                  <Button size="small" icon={<FileExcelOutlined />} onClick={exportToExcel}>导出 Excel</Button>
                </div>
                <div className="grid grid-cols-4 gap-3">
                  {batchResults.map((r, i) => (
                    <div key={i} className={`rounded-lg overflow-hidden border ${r.plate_number && r.plate_number !== '未识别' && r.plate_number !== '失败' ? 'border-gray-600 bg-[#0a0f1a]' : 'border-red-900/30 bg-red-950/20'}`}>
                      <div className="aspect-[4/3] bg-black/60 flex items-center justify-center overflow-hidden">{r.thumbnail ? <img src={r.thumbnail} alt="" className="w-full h-full object-cover" /> : <CarOutlined className="text-2xl text-gray-600" />}</div>
                      <div className="p-2">
                        <p className={`font-mono text-sm font-bold truncate ${r.plate_number && r.plate_number !== '未识别' && r.plate_number !== '失败' ? 'text-green-400' : 'text-red-400'}`}>{r.plate_number || '-'}</p>
                        <div className="flex items-center gap-1 mt-1 flex-wrap">
                          {r.confidence > 0 && <span className="text-[10px] text-gray-500">{(r.confidence * 100).toFixed(1)}%</span>}
                          {r.plate_color && r.plate_color !== '未知' && <Tag color={COLOR_MAP[r.plate_color]} className="text-[10px] leading-none px-1">{r.plate_color}</Tag>}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </Card>
        )}

        {/* ===== 违章看板 ===== */}
        {activeTab === 'violations' && (
          <Card className="bg-[#131a2e] border-gray-700/50">
            <Tabs activeKey={violationTab} onChange={setViolationTab} size="small" items={[
              { key: 'list', label: <span><WarningOutlined /> 违章列表</span> },
              { key: 'stats', label: <span><BarChartOutlined /> 统计分析</span> },
            ]} />
            {violationTab === 'list' && (
              <div className="mt-4">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-base font-bold">违章记录 <Tag color="red">{violations.length}</Tag> <Tag color="orange">{violations.filter(v => !v.is_confirmed).length} 待审核</Tag></h3>
                  <Space>
                    <Button size="small" icon={<FileExcelOutlined />} onClick={exportToExcel}>导出</Button>
                    <Button size="small" icon={<ReloadOutlined />} onClick={loadViolations}>刷新</Button>
                  </Space>
                </div>
                <Table dataSource={violations} columns={violationColumns} rowKey="id" size="small" pagination={{ pageSize: 10 }} scroll={{ y: 400 }} />
              </div>
            )}
            {violationTab === 'stats' && (
              <div className="mt-4">
                <Row gutter={[12, 12]}>
                  {Object.entries(violationStats).map(([type, count]) => (
                    <Col span={8} key={type}>
                      <Card size="small" className="bg-[#0a0f1a] border-gray-700/30">
                        <Statistic title={<Tag color={VIOLATION_COLOR_MAP[type] || 'default'}>{type}</Tag>} value={count} suffix="起" valueStyle={{ color: '#ff4d4f' }} />
                      </Card>
                    </Col>
                  ))}
                </Row>
                {Object.keys(violationStats).length === 0 && <Empty description={<span className="text-gray-500">暂无违章数据</span>} className="py-12" />}
              </div>
            )}
          </Card>
        )}

        {/* ===== 视频流管理 ===== */}
        {activeTab === 'streams' && (
          <Card className="bg-[#131a2e] border-gray-700/50">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-base font-bold flex items-center gap-2"><VideoCameraOutlined /> 视频流管理</h3>
              <Button type="primary" size="small" icon={<VideoCameraOutlined />} onClick={() => setShowAddStream(true)}>添加视频流</Button>
            </div>
            <Row gutter={[12, 12]}>
              {Object.entries(streams).map(([id, info]) => (
                <Col span={8} key={id}>
                  <Card size="small" className="bg-[#0a0f1a] border-gray-700/30">
                    <div className="flex items-center justify-between">
                      <div>
                        <Text strong style={{ color: '#fff' }}>{id}</Text>
                        <br /><Text type="secondary" className="text-xs">{info.channel || '未分配车道'}</Text>
                        <br /><Text type="secondary" className="text-xs">{info.source}</Text>
                      </div>
                      <div className="text-right">
                        <Badge status={info.running ? 'success' : 'error'} text={info.running ? '运行中' : '已停止'} />
                        <br />
                        <Button size="small" danger onClick={() => handleRemoveStream(id)}>移除</Button>
                      </div>
                    </div>
                  </Card>
                </Col>
              ))}
              {Object.keys(streams).length === 0 && <Col span={24}><Empty description={<span className="text-gray-500">暂无视频流，点击"添加视频流"开始</span>} className="py-8" /></Col>}
            </Row>
          </Card>
        )}

        {/* ===== 历史记录 ===== */}
        {activeTab === 'history' && (
          <Card className="bg-[#131a2e] border-gray-700/50">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-base font-bold flex items-center gap-2"><HistoryOutlined /> 识别历史{history.length > 0 && <Tag color="green">{history.length}</Tag>}</h3>
              <Space>
                <Button size="small" icon={<FileExcelOutlined />} onClick={exportToExcel}>导出 Excel</Button>
                <Button size="small" danger icon={<DeleteOutlined />} onClick={() => { setHistory([]); localStorage.removeItem(HISTORY_KEY); message.success('历史记录已清空') }}>清空</Button>
              </Space>
            </div>
            {history.length === 0 ? <Empty description={<span className="text-gray-500">暂无识别记录</span>} className="py-12" /> : (
              <div className="grid grid-cols-4 gap-3">
                {history.map(r => (
                  <div key={r.id} className="rounded-lg overflow-hidden border border-gray-700/30 bg-[#0a0f1a]">
                    <div className="aspect-[4/3] bg-black/40 flex items-center justify-center overflow-hidden">
                      {r.thumbnail ? <img src={r.thumbnail} alt="" className="w-full h-full object-cover" /> : <CarOutlined className="text-xl text-gray-600" />}
                    </div>
                    <div className="p-2">
                      <p className="font-mono text-sm font-bold text-green-400 truncate">{r.plate_number}</p>
                      <div className="flex items-center gap-1 mt-1 flex-wrap">
                        <span className="text-[10px] text-gray-500">{(r.confidence * 100).toFixed(1)}%</span>
                        {r.plate_type && <Tag color={r.plate_type === '新能源' ? 'green' : 'blue'} className="text-[10px] leading-none px-1">{r.plate_type}</Tag>}
                        {r.plate_color && r.plate_color !== '未知' && <Tag color={COLOR_MAP[r.plate_color]} className="text-[10px] leading-none px-1">{r.plate_color}</Tag>}
                      </div>
                      <p className="text-[10px] text-gray-600 mt-1 truncate">{r.timestamp}</p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Card>
        )}
      </div>

      {/* ==================== 弹窗 ==================== */}

      {/* 添加视频流 */}
      <Modal title="添加视频流" open={showAddStream} onCancel={() => setShowAddStream(false)} footer={null}>
        <Form form={streamForm} layout="vertical" onFinish={handleAddStream}>
          <Form.Item name="stream_id" label="流ID" rules={[{ required: true }]}><Input placeholder="camera_01" /></Form.Item>
          <Form.Item name="source" label="视频源" rules={[{ required: true }]} help="支持 RTSP URL、本地视频路径、摄像头ID"><Input placeholder="rtsp://192.168.1.100:554/stream1" /></Form.Item>
          <Form.Item name="channel_id" label="车道编号"><Input placeholder="K182+300 上行车道1" /></Form.Item>
          <Form.Item><Button type="primary" htmlType="submit" block>添加</Button></Form.Item>
        </Form>
      </Modal>

      {/* 设置 */}
      <Modal title="系统设置" open={showSettings} onCancel={() => setShowSettings(false)} footer={null}>
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <Text>质量评估过滤</Text>
            <Switch checked={settings.qualityFilter} onChange={v => setSettings(s => ({ ...s, qualityFilter: v })} />
          </div>
          <div className="flex items-center justify-between">
            <Text>语言模型纠错</Text>
            <Switch checked={settings.lmCorrection} onChange={v => setSettings(s => ({ ...s, lmCorrection: v })} />
          </div>
          <div className="flex items-center justify-between">
            <Text>车辆追踪</Text>
            <Switch checked={settings.tracking} onChange={v => setSettings(s => ({ ...s, tracking: v })} />
          </div>
          <Divider />
          {systemHealth && (
            <Descriptions size="small" column={1} title="系统状态">
              <Descriptions.Item label="YOLO V3">{systemHealth.models?.yolo_v3_loaded ? '已加载' : '未加载'}</Descriptions.Item>
              <Descriptions.Item label="YOLO 绿牌">{systemHealth.models?.yolo_green_loaded ? '已加载' : '未加载'}</Descriptions.Item>
              <Descriptions.Item label="CCT 识别器">{systemHealth.models?.recognizer_loaded ? '已加载' : '未加载'}</Descriptions.Item>
              <Descriptions.Item label="语言模型">{systemHealth.models?.lm_enabled ? '已启用' : '未启用'}</Descriptions.Item>
              <Descriptions.Item label="视频流">{Object.keys(systemHealth.modules?.video_streams || {}).length} 路</Descriptions.Item>
              <Descriptions.Item label="活跃追踪">{systemHealth.modules?.active_tracks || 0} 个</Descriptions.Item>
            </Descriptions>
          )}
        </div>
      </Modal>
    </div>
  )
}

export default InferencePage
