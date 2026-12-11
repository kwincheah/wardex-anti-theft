using System.Collections.Concurrent;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using Wardex.Core.Interfaces;
using Wardex.Core.Models;
using Wardex.Core.Utilities;

namespace Wardex.Infrastructure.Notifications;

public sealed class TelegramNotifier : INotifier
{
    private const long MaxTelegramVideoBytes = 48L * 1024L * 1024L;
    private readonly IEventRepository _repo;
    private readonly ISecretProtector _protector;
    private readonly HttpClient _http;
    private readonly ConcurrentDictionary<string, string> _shortKeyToEventId = new();
    private CancellationTokenSource? _pollCts;
    private Task? _pollTask;
    private long _lastUpdateOffset;

    public event Func<string, string, string, Task>? OnTelegramVerdictReceived;

    public TelegramNotifier(IEventRepository repo, ISecretProtector protector, HttpClient? httpClient = null)
    {
        _repo = repo;
        _protector = protector;
        _http = httpClient ?? new HttpClient { Timeout = TimeSpan.FromSeconds(45) };
    }

    public async Task<(bool Success, string Message)> SendTheftAlertAsync(TheftAlertEvent alert, CancellationToken ct)
    {
        var settings = await _repo.GetSettingsAsync(ct);
        if (!settings.TelegramEnabled)
            return (false, "Telegram disabled");

        var token = _protector.Unprotect(settings.EncryptedTelegramBotToken).Trim();
        var chatId = settings.TelegramChatId.Trim();
        if (string.IsNullOrEmpty(token) || string.IsNullOrEmpty(chatId))
            return (false, "Telegram token or chat ID missing");

        var caption = BuildAlertCaptionHtml(alert);
        var replyMarkupJson = BuildDecisionKeyboardJson(alert.EventId);
        return await SendAlertPayloadAsync(token, chatId, caption, replyMarkupJson, alert.ClipPath, alert.GridPath, ct);
    }

    public Task<(bool Success, string Message)> SendTestMessageAsync(string botToken, string chatId, CancellationToken ct)
    {
        return SendAlertPayloadAsync(
            botToken.Trim(),
            chatId.Trim(),
            "<b>Wardex</b>\n✅ Telegram notifications connected.\n🕒 " + WebUtility.HtmlEncode(WardexTime.FormatTelegram(DateTime.UtcNow)),
            null,
            null,
            null,
            ct);
    }

    public void StartCallbackListener(CancellationToken ct)
    {
        if (_pollTask is not null && !_pollTask.IsCompleted)
            return;
        _pollCts?.Cancel();
        _pollCts?.Dispose();
        _pollCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var loopCt = _pollCts.Token;
        _pollTask = Task.Run(() => PollCallbacksLoopAsync(loopCt), loopCt);
    }

    private string BuildCallbackKey(string eventId)
    {
        if (System.Text.Encoding.UTF8.GetByteCount(eventId) <= 56)
            return eventId;
        var shortKey = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(eventId)))[..16];
        _shortKeyToEventId[shortKey] = eventId;
        return shortKey;
    }

    private string ResolveEventIdFromKey(string cbKey)
        => _shortKeyToEventId.TryGetValue(cbKey, out var full) ? full : cbKey;

    private string BuildDecisionKeyboardJson(string eventId)
    {
        var key = BuildCallbackKey(eventId);
        return JsonSerializer.Serialize(new
        {
            inline_keyboard = new[]
            {
                new[]
                {
                    new { text = "🚨 Confirmed Theft", callback_data = $"v:T:{key}" },
                    new { text = "✅ False Alarm", callback_data = $"v:F:{key}" },
                },
            },
        });
    }

    private string BuildChangeVerdictKeyboardJson(string eventId)
    {
        var key = BuildCallbackKey(eventId);
        return JsonSerializer.Serialize(new
        {
            inline_keyboard = new[]
            {
                new[]
                {
                    new { text = "↩️ Change Verdict", callback_data = $"v:C:{key}" },
                },
            },
        });
    }

    public static string BuildAlertCaptionHtml(TheftAlertEvent alert)
    {
        var camLabel = WebUtility.HtmlEncode(string.IsNullOrWhiteSpace(alert.CameraName) ? alert.CameraId : alert.CameraName);
        var timeText = WebUtility.HtmlEncode(WardexTime.FormatTelegram(alert.TimestampUtc));
        var rawSummary = (alert.Justification ?? string.Empty).Trim();
        if (rawSummary.Length > 320)
            rawSummary = rawSummary[..317] + "...";
        var summaryHtml = WebUtility.HtmlEncode(string.IsNullOrEmpty(rawSummary) ? "Review attached clip." : rawSummary);

        return
            $"🚨 <b>Wardex Alert</b> · <b>{alert.ConfidencePct:F0}%</b>\n" +
            $"📍 {camLabel} · Track #{alert.TrackId}\n" +
            $"🕒 {timeText}\n\n" +
            $"📝 {summaryHtml}";
    }

    private async Task<(bool Success, string Message)> SendAlertPayloadAsync(
        string token,
        string chatId,
        string htmlText,
        string? replyMarkupJson,
        string? videoPath,
        string? photoPath,
        CancellationToken ct)
    {
        if (string.IsNullOrEmpty(token) || string.IsNullOrEmpty(chatId))
            return (false, "Missing bot token or chat ID.");

        try
        {
            if (!string.IsNullOrWhiteSpace(videoPath) && File.Exists(videoPath))
            {
                var fi = new FileInfo(videoPath);
                if (fi.Length > 0 && fi.Length <= MaxTelegramVideoBytes)
                {
                    using var form = new MultipartFormDataContent();
                    form.Add(new StringContent(chatId), "chat_id");
                    form.Add(new StringContent(htmlText.Length > 1000 ? htmlText[..1000] : htmlText), "caption");
                    form.Add(new StringContent("HTML"), "parse_mode");
                    form.Add(new StringContent("true"), "supports_streaming");
                    if (!string.IsNullOrWhiteSpace(replyMarkupJson))
                        form.Add(new StringContent(replyMarkupJson), "reply_markup");

                    var bytes = await File.ReadAllBytesAsync(videoPath, ct);
                    var vidContent = new ByteArrayContent(bytes);
                    vidContent.Headers.ContentType = MediaTypeHeaderValue.Parse("video/mp4");
                    form.Add(vidContent, "video", Path.GetFileName(videoPath));

                    using var resp = await _http.PostAsync($"https://api.telegram.org/bot{token}/sendVideo", form, ct);
                    if (resp.IsSuccessStatusCode)
                        return (true, "Video alert sent");
                }
            }

            if (!string.IsNullOrWhiteSpace(photoPath) && File.Exists(photoPath))
            {
                using var form = new MultipartFormDataContent();
                form.Add(new StringContent(chatId), "chat_id");
                form.Add(new StringContent(htmlText.Length > 1000 ? htmlText[..1000] : htmlText), "caption");
                form.Add(new StringContent("HTML"), "parse_mode");
                if (!string.IsNullOrWhiteSpace(replyMarkupJson))
                    form.Add(new StringContent(replyMarkupJson), "reply_markup");

                var bytes = await File.ReadAllBytesAsync(photoPath, ct);
                var imgContent = new ByteArrayContent(bytes);
                imgContent.Headers.ContentType = MediaTypeHeaderValue.Parse("image/jpeg");
                form.Add(imgContent, "photo", Path.GetFileName(photoPath));

                using var resp = await _http.PostAsync($"https://api.telegram.org/bot{token}/sendPhoto", form, ct);
                if (!resp.IsSuccessStatusCode)
                    return (false, $"Telegram HTTP {(int)resp.StatusCode}");
                return (true, "Photo alert sent");
            }
            else
            {
                var body = new Dictionary<string, object>
                {
                    ["chat_id"] = chatId,
                    ["text"] = htmlText,
                    ["parse_mode"] = "HTML",
                };
                if (!string.IsNullOrWhiteSpace(replyMarkupJson))
                    body["reply_markup"] = JsonSerializer.Deserialize<JsonElement>(replyMarkupJson);

                using var resp = await _http.PostAsJsonAsync(
                    $"https://api.telegram.org/bot{token}/sendMessage",
                    body,
                    ct);
                if (!resp.IsSuccessStatusCode)
                    return (false, $"Telegram HTTP {(int)resp.StatusCode}");
                return (true, "Message sent");
            }
        }
        catch (Exception ex)
        {
            return (false, ex.Message);
        }
    }

    private async Task PollCallbacksLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var settings = await _repo.GetSettingsAsync(ct);
                var token = settings.TelegramEnabled ? _protector.Unprotect(settings.EncryptedTelegramBotToken).Trim() : string.Empty;
                var chatId = settings.TelegramChatId.Trim();
                if (string.IsNullOrEmpty(token) || string.IsNullOrEmpty(chatId))
                {
                    await Task.Delay(5000, ct);
                    continue;
                }

                var url = $"https://api.telegram.org/bot{token}/getUpdates?offset={_lastUpdateOffset}&timeout=20&allowed_updates=%5B%22callback_query%22%5D";
                using var resp = await _http.GetAsync(url, ct);
                if (!resp.IsSuccessStatusCode)
                {
                    await Task.Delay(4000, ct);
                    continue;
                }

                var raw = await resp.Content.ReadAsStringAsync(ct);
                using var doc = JsonDocument.Parse(raw);
                if (!doc.RootElement.TryGetProperty("ok", out var okEl) || !okEl.GetBoolean())
                {
                    await Task.Delay(3000, ct);
                    continue;
                }

                if (doc.RootElement.TryGetProperty("result", out var results) && results.ValueKind == JsonValueKind.Array)
                {
                    foreach (var upd in results.EnumerateArray())
                    {
                        if (upd.TryGetProperty("update_id", out var uidEl) && uidEl.TryGetInt64(out var uid))
                            _lastUpdateOffset = Math.Max(_lastUpdateOffset, uid + 1);
                        if (upd.TryGetProperty("callback_query", out var cq))
                            await ProcessCallbackQueryJsonAsync(cq, token, chatId, ct);
                    }
                }
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch
            {
                try { await Task.Delay(3000, ct); } catch { break; }
            }
        }
    }

    public async Task<bool> ProcessCallbackQueryJsonAsync(
        JsonElement callbackQuery,
        string botToken,
        string allowedChatId,
        CancellationToken ct)
    {
        if (!callbackQuery.TryGetProperty("id", out var cqIdEl) ||
            !callbackQuery.TryGetProperty("data", out var dataEl))
            return false;

        var cqId = cqIdEl.GetString() ?? string.Empty;
        var data = dataEl.GetString() ?? string.Empty;
        if (string.IsNullOrEmpty(cqId) || !data.StartsWith("v:", StringComparison.Ordinal))
            return false;

        if (!callbackQuery.TryGetProperty("message", out var msgEl) ||
            !msgEl.TryGetProperty("chat", out var chatEl) ||
            !chatEl.TryGetProperty("id", out var chatIdEl) ||
            !msgEl.TryGetProperty("message_id", out var msgIdEl))
            return false;

        var msgChatId = chatIdEl.ValueKind == JsonValueKind.Number
            ? chatIdEl.GetInt64().ToString()
            : (chatIdEl.GetString() ?? string.Empty);
        if (!string.Equals(msgChatId.Trim(), allowedChatId.Trim(), StringComparison.Ordinal))
            return false;

        var messageId = msgIdEl.GetInt64();
        var parts = data.Split(':', 3);
        if (parts.Length < 3)
            return false;

        var action = parts[1];
        var eventId = ResolveEventIdFromKey(parts[2]);

        var reviewer = "Telegram";
        if (callbackQuery.TryGetProperty("from", out var fromEl))
        {
            var firstName = fromEl.TryGetProperty("first_name", out var fnEl) ? (fnEl.GetString() ?? string.Empty).Trim() : string.Empty;
            if (!string.IsNullOrEmpty(firstName))
                reviewer = $"Telegram · {firstName}";
        }

        if (action == "C")
        {
            await AnswerCallbackAsync(botToken, cqId, "Select updated verdict", ct);
            await EditMessageReplyMarkupAsync(botToken, msgChatId, messageId, BuildDecisionKeyboardJson(eventId), ct);
            return true;
        }

        if (action is not ("T" or "F"))
            return false;

        var verdict = action == "T" ? "ConfirmedTheft" : "FalseAlarm";
        await _repo.SubmitReviewAsync(eventId, verdict, "Reviewed via Telegram", reviewer, null, ct);
        if (OnTelegramVerdictReceived is not null)
        {
            foreach (Func<string, string, string, Task> handler in OnTelegramVerdictReceived.GetInvocationList())
            {
                try { await handler(eventId, verdict, reviewer); } catch { }
            }
        }

        var toastText = verdict == "ConfirmedTheft" ? "Marked as Confirmed Theft" : "Marked as False Alarm";
        await AnswerCallbackAsync(botToken, cqId, toastText, ct);

        bool hasCaption = msgEl.TryGetProperty("caption", out var capEl) && capEl.ValueKind == JsonValueKind.String;
        var baseText = hasCaption
            ? (capEl.GetString() ?? string.Empty)
            : (msgEl.TryGetProperty("text", out var txtEl) ? (txtEl.GetString() ?? string.Empty) : string.Empty);

        int prevIdx = baseText.IndexOf("\n\nVerdict:", StringComparison.Ordinal);
        if (prevIdx >= 0)
            baseText = baseText[..prevIdx];

        var badge = verdict == "ConfirmedTheft" ? "🚨 Confirmed Theft" : "✅ False Alarm";
        var updatedHtml =
            $"{WebUtility.HtmlEncode(baseText)}\n\n" +
            $"<b>Verdict:</b> {badge} ({WebUtility.HtmlEncode(reviewer)} · {WardexTime.NowGmt8:HH:mm} GMT+8)";

        var changeMarkup = BuildChangeVerdictKeyboardJson(eventId);
        if (hasCaption)
            await EditMessageCaptionAsync(botToken, msgChatId, messageId, updatedHtml, changeMarkup, ct);
        else
            await EditMessageTextAsync(botToken, msgChatId, messageId, updatedHtml, changeMarkup, ct);

        return true;
    }

    private Task AnswerCallbackAsync(string token, string callbackQueryId, string text, CancellationToken ct)
        => _http.PostAsJsonAsync(
            $"https://api.telegram.org/bot{token}/answerCallbackQuery",
            new { callback_query_id = callbackQueryId, text },
            ct);

    private Task EditMessageReplyMarkupAsync(string token, string chatId, long messageId, string replyMarkupJson, CancellationToken ct)
        => _http.PostAsJsonAsync(
            $"https://api.telegram.org/bot{token}/editMessageReplyMarkup",
            new
            {
                chat_id = chatId,
                message_id = messageId,
                reply_markup = JsonSerializer.Deserialize<JsonElement>(replyMarkupJson),
            },
            ct);

    private Task EditMessageCaptionAsync(string token, string chatId, long messageId, string captionHtml, string replyMarkupJson, CancellationToken ct)
        => _http.PostAsJsonAsync(
            $"https://api.telegram.org/bot{token}/editMessageCaption",
            new
            {
                chat_id = chatId,
                message_id = messageId,
                caption = captionHtml.Length > 1000 ? captionHtml[..1000] : captionHtml,
                parse_mode = "HTML",
                reply_markup = JsonSerializer.Deserialize<JsonElement>(replyMarkupJson),
            },
            ct);

    private Task EditMessageTextAsync(string token, string chatId, long messageId, string textHtml, string replyMarkupJson, CancellationToken ct)
        => _http.PostAsJsonAsync(
            $"https://api.telegram.org/bot{token}/editMessageText",
            new
            {
                chat_id = chatId,
                message_id = messageId,
                text = textHtml,
                parse_mode = "HTML",
                reply_markup = JsonSerializer.Deserialize<JsonElement>(replyMarkupJson),
            },
            ct);
}
